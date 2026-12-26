"""Dashboard tương tác cho phân tích mô tả RT-IoT2022."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.analysis import (
    DURATION_SCENARIOS, METRICS, correlation_table, duration_sample, kpis, lorenz,
    service_tables, shares, tvd,
)
from src.preprocessing import (
    CORR_COLUMNS, CORR_NAMES, KS, LABEL, LABELS, PARQUET, PAYLOAD, RARE, RESULTS,
    UCI, d4, payload_order, read_d1, read_table,
)
from src.sampling import BENCHMARK_PLOTS, MEMORY_SCOPE, METHODS, SIZES, miss_probability, sample_indices, threshold

PAGES = ("Tổng quan", "Thứ hạng và cực đại", "Dịch vụ và tương quan", "Lấy mẫu", "Chất lượng dữ liệu")
COLORS = dict(zip(LABELS, ["#17827d", "#456fa9", "#c8583d", "#8160a0", "#926916", "#b2577f",
                           "#447954", "#556a86", "#a45127", "#287eaa", "#6460a3", "#6d7341"]))
APP_COLUMNS = list(dict.fromkeys(["row_id", LABEL, "proto", "is_attack", "service_known", "packets", *CORR_COLUMNS]))
FILTER_KEYS = ("filter_labels", "filter_protocol", "filter_service", "trim", "focus",
               "method", "m", "unit", "corr", "corr_scenario")


def number(value):
    return f"{value:,.0f}".replace(",", ".")


def pct(value):
    return "Không xác định" if not np.isfinite(value) else f"{value:.2f}%".replace(".", ",")


@st.cache_data(show_spinner=False)
def dataset(path_revision):
    return read_d1(APP_COLUMNS)


def reset():
    for key in FILTER_KEYS:
        st.session_state.pop(key, None)


def chart(fig, key, height=375):
    fig.update_layout(
        template="plotly_white", height=height, margin=dict(l=12, r=18, t=12, b=20),
        font=dict(family="Segoe UI, Arial, sans-serif", color="#233a51", size=13),
        hoverlabel=dict(bgcolor="white", font_color="#132d44"),
        paper_bgcolor="white", plot_bgcolor="white",
    )
    st.plotly_chart(fig, key=key, width="stretch", config={"displaylogo": False})


def kpi_strip(data):
    k = kpis(data)
    with st.container(key="kpi_strip"):
        columns = st.columns(4)
        columns[0].metric("Luồng đang xét", number(k["n"]))
        columns[1].metric("Luồng tấn công", pct(k["attack_pct"]))
        columns[2].metric("Gói hai chiều", number(k["packets"]))
        columns[3].metric("Payload (byte)", number(k["payload"]))


def overview(data, enhanced):
    st.header("Cơ cấu lưu lượng")
    values = shares(data).reset_index()
    a, b = st.columns([1.35, 1])
    with a:
        st.subheader("Số luồng theo nhãn")
        fig = px.bar(values.sort_values("flows"), x="flows", y=LABEL, color=LABEL,
                     color_discrete_map=COLORS, orientation="h", hover_data=["flows_pct"],
                     labels={"flows": "Số luồng", LABEL: "Nhãn", "flows_pct": "Tỷ lệ (%)"})
        fig.update_layout(showlegend=False)
        chart(fig, "b1", 430)
    with b:
        st.subheader("Giao thức trong từng nhãn")
        proto = pd.crosstab(data[LABEL], data.proto)
        rates = proto.div(proto.sum(axis=1), axis=0) * 100
        fig = go.Figure(go.Heatmap(x=rates.columns, y=rates.index, z=rates.to_numpy(),
                                   zmin=0, zmax=100, colorscale="Teal", colorbar_title="%",
                                   customdata=proto.to_numpy(),
                                   hovertemplate="%{y}<br>%{x} %{z:.2f}% (%{customdata} luồng)<extra></extra>"))
        chart(fig, "b2", 430)
    if enhanced:
        st.caption(f"Tỷ lệ giao thức dùng mẫu số từng nhãn. Biểu đồ số luồng dùng {number(len(data))} luồng đang xét.")
    with st.expander("Bảng số luồng, gói và payload"):
        st.dataframe(values[[LABEL, "flows", "packets", "payload"]], hide_index=True)


def compare_ranks(reference, alternate, metric, suffix):
    columns = [metric, f"{metric}_pct", f"{metric}_rank"]
    selected = alternate[columns].reindex(reference.index)
    selected[metric] = selected[metric].fillna(0)
    if alternate[metric].sum() > 0:
        selected[f"{metric}_pct"] = selected[f"{metric}_pct"].fillna(0)
    return reference[columns].add_suffix("_goc").join(selected.add_suffix(suffix)).reset_index()


def lorenz_panel(original, remaining, k):
    curves = [(original, "D1 đang xét", "#356aa6"), (remaining, f"Sau khi bỏ {k}", "#167e7d")]
    fig = go.Figure()
    fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines", name="Bình đẳng",
                    line=dict(color="#8293a5", dash="dash"))
    metrics = st.columns(2)
    for column, (frame, label, color) in zip(metrics, curves):
        x, y, gini = lorenz(frame[PAYLOAD])
        if not np.isfinite(gini):
            column.info(f"{label} có tổng payload bằng 0. Gini không xác định.")
            continue
        column.metric(f"Gini · {label}", f"{gini:.4f}".replace(".", ","))
        points = np.linspace(0, len(x) - 1, min(1200, len(x)), dtype=int)
        fig.add_scatter(x=x[points], y=y[points], mode="lines", name=label, line=dict(color=color))
    if len(fig.data) > 1:
        fig.update_xaxes(title="Tỷ phần luồng tích lũy", range=[0, 1], tickformat=".0%")
        fig.update_yaxes(title="Tỷ phần payload tích lũy", range=[0, 1], tickformat=".0%")
        chart(fig, "lorenz", 355)


def d1_d2_comparison(data, reference, metric):
    with st.expander("So sánh D1 và D2 với cùng bộ lọc"):
        if not (RESULTS / "duplicates.csv").is_file():
            st.info("Chạy notebook 02 để tạo danh sách row_id lặp.")
            return
        repeats = read_table("duplicates").row_id
        compact = data.loc[~data.row_id.isin(repeats)]
        left, right = st.columns(2)
        left.metric("D1 sau lọc", number(len(data)))
        right.metric("D2 sau lọc", number(len(compact)))
        table = compare_ranks(reference, shares(compact), metric, "_d2")
        st.dataframe(table.sort_values(f"{metric}_rank_goc").rename(columns={
            LABEL: "Nhãn", f"{metric}_goc": "Tổng D1", f"{metric}_pct_goc": "Tỷ trọng D1 (%)",
            f"{metric}_rank_goc": "Hạng D1", f"{metric}_d2": "Tổng D2",
            f"{metric}_pct_d2": "Tỷ trọng D2 (%)", f"{metric}_rank_d2": "Hạng D2",
        }), hide_index=True)


def ranking(data, enhanced):
    st.header("Thứ hạng theo đơn vị và luồng cực đại")
    c1, c2, c3 = st.columns(3)
    metric = c1.selectbox("Đơn vị", tuple(METRICS), format_func=METRICS.get, key="unit")
    k = c2.selectbox("Số luồng tải lớn nhất tạm bỏ (k)", KS, key="trim")
    highlight = c3.selectbox("Tô đậm nhãn", ["Tất cả", *sorted(data[LABEL].unique())], key="focus")
    if k >= len(data):
        st.warning(f"Tập chỉ còn {number(len(data))} luồng. Hãy chọn k nhỏ hơn số luồng.")
        return
    ordered = payload_order(data)
    remaining = d4(ordered, k)
    reference = shares(data)
    filtered = shares(remaining)
    ranking_rows = compare_ranks(reference, filtered, metric, "_sau")
    rank_columns = [f"{name}_rank" for name in METRICS]
    fig = go.Figure()
    for name, values in reference.iterrows():
        fig.add_scatter(x=list(METRICS.values()), y=values[rank_columns], mode="lines+markers",
                        name=name, line=dict(color=COLORS[name], width=3 if highlight == name else 1.8),
                        opacity=1 if highlight in ("Tất cả", name) else .23,
                        customdata=[number(values[measure]) for measure in METRICS],
                        text=[pct(values[f"{measure}_pct"]) for measure in METRICS],
                        hovertemplate="%{fullData.name}<br>%{x}: %{customdata}<br>Hạng %{y} · %{text}<extra></extra>")
    fig.update_yaxes(autorange="reversed", title="Hạng", dtick=1)
    fig.update_layout(legend=dict(orientation="h", y=-.17))
    chart(fig, "m1", 400)
    before, after = st.columns(2)
    before.metric("Payload gốc (byte)", number(data[PAYLOAD].sum()))
    after.metric("Payload còn lại (byte)", number(remaining[PAYLOAD].sum()))
    if enhanced:
        st.caption(f"Thứ hạng gốc tính trên {number(len(data))} luồng. Hạng sau tạm bỏ k tính trên {number(len(remaining))} luồng.")
        if k:
            st.caption(f"Luồng lớn nhất đã loại có row_id {int(ordered.row_id.iloc[0])}, nhãn {ordered[LABEL].iloc[0]}, payload {number(ordered[PAYLOAD].iloc[0])} byte.")
        leaders = filtered.index[filtered[f"{metric}_rank"].eq(1)].tolist()
        absent = reference.index.difference(filtered.index)
        if leaders:
            st.caption(f"Hạng 1 sau khi bỏ {k} thuộc {', '.join(leaders)}. "
                       f"Chênh lệch tổng {METRICS[metric].lower()} là "
                       f"{number(filtered[metric].sum() - reference[metric].sum())}. "
                       f"Có {len(absent)} nhãn vắng.")
    st.subheader(f"{METRICS[metric]} trước và sau khi tạm bỏ cực đại")
    st.dataframe(ranking_rows.sort_values(f"{metric}_rank_goc").rename(columns={
        LABEL: "Nhãn", f"{metric}_goc": "Tổng gốc", f"{metric}_pct_goc": "Tỷ trọng gốc (%)",
        f"{metric}_rank_goc": "Hạng gốc", f"{metric}_sau": "Tổng sau",
        f"{metric}_pct_sau": "Tỷ trọng sau (%)", f"{metric}_rank_sau": "Hạng sau",
    }), hide_index=True)
    st.subheader("Đường Lorenz và hệ số Gini")
    lorenz_panel(data, remaining, k)
    d1_d2_comparison(data, reference, metric)


def service_corr(base, data, enhanced, original_size):
    st.header("Dịch vụ và tương quan")
    service_reference = "D1" if len(base) == original_size else "Theo nhãn và giao thức"
    detail, rates = service_tables(base, reference_scope=service_reference)
    fig = px.bar(rates, x="scope", y="attack_pct", text=rates.attack_pct.map(pct),
                 color="scope", color_discrete_sequence=["#426ba5", "#177c77", "#c65339"],
                 custom_data=["attacks", "n"], labels={"scope": "Tập so sánh", "attack_pct": "Tấn công (%)"})
    fig.update_traces(hovertemplate="%{x}<br>%{customdata[0]:,} / %{customdata[1]:,} luồng<br>%{y:.2f}%<extra></extra>",
                      textposition="outside")
    fig.update_layout(showlegend=False)
    fig.update_yaxes(range=[0, 112])
    scopes = " · ".join(f"{row.scope} {number(row.n)} luồng" for row in rates.itertuples())
    st.caption(f"M2 áp bộ lọc nhãn và giao thức trước khi chia theo dịch vụ. {scopes}.")
    chart(fig, "m2", 300)
    if enhanced:
        datum = rates.loc[rates.scope.eq("Có tên")].iloc[0]
        if datum.n:
            st.caption(f"Có tên dịch vụ: {number(datum.attacks)} / {number(datum.n)} luồng tấn công. Ba cột dùng các mẫu số riêng.")
        else:
            st.caption("Phạm vi này không có luồng với dịch vụ có tên. Tỷ lệ tấn công của nhóm đó không xác định.")
        lost = detail.index[detail["all"].gt(0) & detail.known.eq(0)].tolist()
        if lost:
            st.warning("Nhãn vắng khi giữ dịch vụ có tên: " + ", ".join(lost))
    with st.expander("Độ bao phủ dịch vụ theo nhãn"):
        keep = detail.loc[detail["all"].gt(0), ["all", "known", "retained_pct"]]
        st.dataframe(keep.rename(columns={"all": "Luồng gốc", "known": "Có tên", "retained_pct": "Giữ lại (%)"}))
    st.subheader("Hệ số trong nhãn trừ hệ số chung")
    controls = st.columns(2)
    method = controls[0].radio("Hệ số tương quan", ["spearman", "pearson"],
                               format_func=str.title, horizontal=True, key="corr")
    scenario = controls[1].selectbox("Kịch bản thời lượng M4.1", tuple(DURATION_SCENARIOS), key="corr_scenario")
    sample = duration_sample(data, scenario)
    st.caption(f"M4 áp tất cả bộ lọc lên {number(len(data))} luồng. "
               f"{method.title()} trên {scenario} dùng {number(len(sample))} luồng. {DURATION_SCENARIOS[scenario]}.")
    if sample.empty:
        st.info("Không có luồng trong kịch bản tương quan đã chọn.")
        return
    corr_reference = "D1" if len(data) == original_size and scenario == "T0" else "Tập đang xét"
    correlations = correlation_table(sample, method, reference_scope=corr_reference)
    groups = correlations.loc[correlations.scope.ne(corr_reference)].copy()
    groups["pair"] = groups.a.map(CORR_NAMES) + " / " + groups.b.map(CORR_NAMES)
    groups["group"] = groups.scope + " (n=" + groups.n.astype(str) + ")"
    matrix = groups.pivot(index="group", columns="pair", values="delta")
    fig = go.Figure(go.Heatmap(x=matrix.columns, y=matrix.index, z=matrix.to_numpy(), zmin=-2, zmax=2,
                               colorscale="RdBu", reversescale=True, colorbar_title="Δ hệ số",
                               hovertemplate="%{y}<br>%{x}<br>Chênh lệch %{z:.3f}<extra></extra>"))
    fig.update_xaxes(tickangle=-38)
    chart(fig, "m4", 475)
    if enhanced:
        st.caption("Ô trống biểu thị cặp không xác định, thường do một biến hằng. Cỡ nhóm nằm trong ngoặc.")
        small = sorted(sample[LABEL].value_counts().loc[lambda sizes: sizes.lt(100)].index)
        if small:
            st.caption(f"Có {len(small)} nhãn dưới 100 luồng trong {scenario}. " + ", ".join(small))
    with st.expander("Hệ số và số giá trị phân biệt"):
        st.dataframe(correlations, hide_index=True)


def benchmark_charts(summary):
    st.caption(f"D1 · 30 seed. Thời gian tính trên Matplotlib tại máy chạy. {MEMORY_SCOPE}")
    for name, panels in BENCHMARK_PLOTS.items():
        fig = make_subplots(rows=1, cols=len(panels), subplot_titles=[title for _, title in panels])
        for panel, (field, title) in enumerate(panels, 1):
            for (method, label), color in zip(METHODS.items(), COLORS.values()):
                rows = summary.loc[summary.method.eq(method)].sort_values("m")
                median = rows[f"{field}_median"]
                fig.add_scatter(x=rows.m, y=median, mode="lines+markers", name=label, legendgroup=method,
                                showlegend=panel == 1, line=dict(color=color),
                                error_y=dict(type="data", symmetric=False,
                                             array=(rows[f"{field}_q3"] - median).clip(lower=0),
                                             arrayminus=(median - rows[f"{field}_q1"]).clip(lower=0)),
                                row=1, col=panel)
            fig.update_xaxes(title="Cỡ mẫu", row=1, col=panel)
            fig.update_yaxes(title=title, rangemode="tozero", row=1, col=panel)
        fig.update_layout(legend=dict(orientation="h", y=-.22))
        chart(fig, name, 365)


def sampling(data, enhanced):
    st.header("Khả năng quan sát nhãn hiếm")
    c1, c2 = st.columns(2)
    method = c1.selectbox("Phương pháp", tuple(METHODS), format_func=METHODS.get, key="method")
    requested = c2.selectbox("Cỡ mẫu vẽ", SIZES, index=1, key="m")
    m = min(requested, len(data))
    if m != requested:
        st.info(f"Yêu cầu {number(requested)} điểm. Đang dùng toàn bộ {number(m)} luồng thỏa bộ lọc.")
    labels = data[LABEL].to_numpy()
    source = data[LABEL].value_counts()
    samples = {name: data.iloc[sample_indices(name, labels, m, 42)] for name in METHODS}
    sample = samples[method]
    sampled_counts = sample[LABEL].value_counts()
    missing = sorted(set(source.index) - set(sampled_counts.index))
    if method == "minimum" and m < np.minimum(source.to_numpy(), 5).sum():
        st.warning("Ngân sách mẫu thấp hơn tổng hạn mức tối thiểu của các nhãn.")
    if enhanced and missing:
        st.warning("Có trong tập đang xét và vắng trong mẫu vẽ: " + ", ".join(missing))
    comparisons = []
    rare_rows = []
    for name, frame in samples.items():
        counts = frame[LABEL].value_counts().reindex(source.index, fill_value=0)
        comparisons.append({"Phương pháp": METHODS[name], "Điểm": m, "Nhãn thấy": frame[LABEL].nunique(),
                            "TVD": tvd(source/len(data), counts/m),
                            **{rare: int(counts.get(rare, 0)) for rare in RARE}})
    for rare in RARE:
        k = int(source.get(rare, 0))
        rare_rows.append({"Nhãn hiếm": rare, "N": len(data), "K": k, "m": m,
                          "P₀ ngẫu nhiên đơn": pct(100*miss_probability(len(data), k, m)) if k else "Không còn trong tập",
                          "m tối thiểu 95%": threshold(len(data), k, .95),
                          "m tối thiểu 99%": threshold(len(data), k, .99)})
    plotting = sample.assign(log_duration=np.log1p(sample.flow_duration), log_payload=np.log1p(sample[PAYLOAD]))
    fig = px.scatter(plotting, x="log_duration", y="log_payload", color=LABEL, color_discrete_map=COLORS,
                     hover_data=["row_id", PAYLOAD], opacity=.5,
                     labels={"log_duration": "log1p(thời lượng theo giây)", "log_payload": "log1p(payload theo byte)", LABEL: "Nhãn"})
    fig.update_traces(marker_size=5)
    chart(fig, "m5", 390)
    st.caption(f"{number(m)} điểm • {len(sampled_counts)}/{len(source)} nhãn • seed 42")
    st.dataframe(pd.DataFrame(comparisons), hide_index=True)
    st.subheader("Xác suất bỏ sót và cỡ mẫu theo bộ lọc")
    st.dataframe(pd.DataFrame(rare_rows), hide_index=True)
    if enhanced:
        st.caption("P₀ và các ngưỡng áp dụng cho từng nhãn khi lấy ngẫu nhiên đều, không hoàn lại. N và K được tính lại theo bộ lọc.")
    with st.expander("Kết quả thực nghiệm trên D1, 30 seed"):
        if not (RESULTS / "m5_summary.csv").is_file():
            st.info("Chạy notebook 07 để tạo bảng đối chiếu trên D1.")
            return
        summary = read_table("m5_summary")
        st.dataframe(summary[["method", "m", "coverage", "rare_retention", "tvd"]], hide_index=True)
        costs = {f"{field}_{q}" for panels in BENCHMARK_PLOTS.values() for field, _ in panels
                 for q in ("q1", "median", "q3")}
        if costs.issubset(summary.columns):
            benchmark_charts(summary)
        else:
            st.info("Chạy lại notebook 07 để cập nhật thời gian kết xuất và phạm vi đo bộ nhớ.")


def quality_page(data):
    st.header("Chất lượng dữ liệu")
    required = ("quality_before", "quality_after", "versions", "outliers", "duplicates", "conflicts")
    if any(not (RESULTS / f"{name}.csv").is_file() for name in required):
        st.info("Chạy notebook 02 và 03 để tạo các bảng chất lượng và tiền xử lý.")
        return
    before, after = read_table("quality_before"), read_table("quality_after")
    versions = read_table("versions").set_index("version")
    repeats, conflicts = read_table("duplicates"), read_table("conflicts")
    st.subheader("Toàn tập · Đối chiếu D0 và D1")
    rows = []
    for name, profile in [("D0", before), ("D1", after)]:
        size, labels = versions.loc[name, ["flows", "labels"]]
        zero = int(profile.loc[profile.field.eq("flow_duration"), "zero"].iloc[0])
        rows.append({"Tập": name, "Số luồng": int(size), "Số nhãn": int(labels),
                     "Ô thiếu": int(profile.missing.sum()), "Luồng lặp": len(repeats),
                     "Thời lượng 0 (%)": zero / size * 100})
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    st.caption(f"Có {number(len(conflicts))} luồng thuộc {conflicts.feature_group_first_row_id.nunique()} nhóm xung đột nhãn.")
    limits = read_table("outliers").loc[lambda table: table.scope.eq("D1") & table.field.eq(PAYLOAD)].iloc[0]
    st.caption(f"Ngưỡng IQR cố định trên toàn D1 cho payload là [{limits.lower:g}, {limits.upper:g}] byte.")
    if data.empty:
        st.info("Không có luồng thỏa bộ lọc để tính tỷ lệ tương tác.")
        return
    counts = {
        "Lặp sau lần đầu": int(data.row_id.isin(repeats.row_id).sum()),
        "Xung đột nhãn": int(data.row_id.isin(conflicts.row_id).sum()),
        "Thời lượng bằng 0": int(data.flow_duration.eq(0).sum()),
        "Payload ngoài ngưỡng IQR D1": int((~data[PAYLOAD].between(limits.lower, limits.upper)).sum()),
    }
    st.subheader("Tập đang xét theo bộ lọc")
    st.caption(f"Mẫu số là {number(len(data))} luồng. Cờ trùng và xung đột được xác định trên D1. "
               "Các nhóm có thể chồng lấn. Cờ ngoại lai là tín hiệu rà soát.")
    table = pd.DataFrame({"Chỉ tiêu": list(counts), "Số luồng": list(counts.values())})
    table["Tỷ lệ (%)"] = table["Số luồng"].div(len(data)).mul(100)
    fig = px.bar(table.iloc[::-1], x="Tỷ lệ (%)", y="Chỉ tiêu", orientation="h",
                 hover_data=["Số luồng"], text=table.iloc[::-1]["Tỷ lệ (%)"].map(pct))
    fig.update_traces(marker_color="#207f79", textposition="outside", cliponaxis=False)
    fig.update_xaxes(range=[0, 110])
    chart(fig, "quality", 330)
    st.dataframe(table, hide_index=True)


def main():
    st.set_page_config(page_title="Phân tích RT-IoT2022", layout="wide")
    st.markdown("""<style>
        .block-container {max-width: 1430px; padding-top: 2.4rem; padding-bottom: 2.5rem;}
        [data-testid="stSidebar"] {border-right: 1px solid #dce7ed;}
        [data-testid="stMetric"] {border: 1px solid #dbe7ed; border-top: 3px solid #207f79;
            background: #f5faf9; border-radius: 9px; padding: 12px 15px;}
        [data-testid="stMetricValue"] {color: #163650; font-variant-numeric: tabular-nums;}
        .st-key-kpi_strip {container-type: inline-size;}
        @container (max-width: 760px) {
            .st-key-kpi_strip [data-testid="stHorizontalBlock"] {
                display: grid; grid-template-columns: repeat(2, minmax(0, 1fr));
            }
            .st-key-kpi_strip [data-testid="stColumn"] {width: 100%; min-width: 0;}
            .st-key-kpi_strip [data-testid="stMetricValue"] {font-size: 1.75rem;}
        }
        @container (max-width: 380px) {
            .st-key-kpi_strip [data-testid="stHorizontalBlock"] {grid-template-columns: minmax(0, 1fr);}
        }
        h1,h2,h3 {color: #163650; letter-spacing: -.025em;}
        .st-key-route {border-bottom: 1px solid #dbe7ed; margin-bottom: .45rem;}
        </style>""", unsafe_allow_html=True)
    st.title("Phân tích lưu lượng RT-IoT2022")
    if not PARQUET.exists():
        st.info("Chưa có bảng phân tích. Chạy python main.py để tạo dữ liệu và bảng kết quả.")
        return
    all_data = dataset(PARQUET.stat().st_mtime_ns)
    with st.sidebar:
        st.header("Bộ lọc")
        labels = st.multiselect("Nhãn", LABELS, default=LABELS, key="filter_labels")
        protocols = sorted(all_data.proto.unique())
        proto = st.multiselect("Giao thức", protocols, default=protocols, key="filter_protocol")
        service = st.radio("Tên dịch vụ", ["Tất cả", "Có tên", "Chưa xác định"], key="filter_service")
        st.button("Đặt lại bộ lọc", on_click=reset)
        variant = st.radio("Phiên bản đọc thử", ["B · Có chú thích", "A · Cơ bản"], key="variant")
        st.markdown(f"[Bộ dữ liệu UCI]({UCI}) · CC BY 4.0")
    route = st.radio("Trang", PAGES, horizontal=True, key="route", label_visibility="collapsed")
    enhanced = variant.startswith("B")
    base = all_data.loc[all_data[LABEL].isin(labels) & all_data.proto.isin(proto)]
    data = base if service == "Tất cả" else base.loc[base.service_known.eq(service == "Có tên")]
    if data.empty:
        if route == PAGES[4]:
            quality_page(data)
        elif route == PAGES[2] and not base.empty:
            service_corr(base, data, enhanced, len(all_data))
        else:
            st.info("Không có luồng thỏa bộ lọc. Đổi điều kiện hoặc chọn Đặt lại bộ lọc.")
        return
    kpi_strip(data)
    if enhanced:
        st.caption(f"{number(len(data))} / {number(len(all_data))} luồng D1 · {data[LABEL].nunique()}/{len(LABELS)} nhãn"
                   f" · Đã loại {number(len(all_data)-len(data))} luồng · Dịch vụ: {service}.")
        lost = sorted(set(LABELS) - set(data[LABEL]))
        if lost:
            st.caption("Nhãn ngoài tập đang xét: " + ", ".join(lost))
    if route == PAGES[0]:
        overview(data, enhanced)
    elif route == PAGES[1]:
        ranking(data, enhanced)
    elif route == PAGES[2]:
        service_corr(base, data, enhanced, len(all_data))
    elif route == PAGES[3]:
        sampling(data, enhanced)
    elif route == PAGES[4]:
        quality_page(data)


main()
