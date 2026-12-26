"""Phân tích mô tả B1–B7, M1–M4 và đối chứng thống kê."""

from itertools import combinations

import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon
from scipy.stats import chi2_contingency, kendalltau, rankdata, spearmanr

from .preprocessing import (
    CORR_COLUMNS, KS, LABEL, LABELS, PAYLOAD, d2, d4, payload_order, read_d1, write_table,
)

METRICS = {"flows": "Luồng", "packets": "Gói", "payload": "Payload (byte)"}
DURATION_SCENARIOS = {
    "T0": "Giữ mọi thời lượng và tốc độ gốc",
    "T1": "Thời lượng dương, giữ tốc độ gốc",
    "T2": "Cùng luồng với T1, tính lại gói/giây bằng số gói chia thời lượng",
}


def tvd(p, q):
    return float(np.abs(np.asarray(p) - np.asarray(q)).sum() / 2)


def kpis(data):
    n = len(data)
    attacks = int(data.is_attack.sum())
    return {
        "n": n, "attacks": attacks, "attack_pct": attacks * 100 / n if n else np.nan,
        "labels": data[LABEL].nunique(), "packets": data.packets.sum(), "payload": data[PAYLOAD].sum(),
    }


def shares(data):
    values = data.groupby(LABEL, sort=True).agg(
        flows=("row_id", "size"), packets=("packets", "sum"), payload=(PAYLOAD, "sum"),
    )
    for metric in METRICS:
        values[f"{metric}_pct"] = values[metric].div(values[metric].sum() or np.nan) * 100
        values[f"{metric}_rank"] = values[metric].rank(ascending=False, method="min")
        if values[metric].sum() == 0:
            values[f"{metric}_rank"] = np.nan
    return values


def duration_by_label(data):
    groups = data.groupby(LABEL, sort=True).flow_duration
    summary = groups.quantile([.25, .5, .75]).unstack().rename(columns={.25: "q1", .5: "median", .75: "q3"})
    return summary.assign(n=groups.size(), unit="giây").reset_index()


def service_distribution(data):
    observed = data.loc[data.service_known, "service"].value_counts().rename_axis("service").reset_index(name="flows")
    common = observed.sort_values(["flows", "service"], ascending=[False, True]).service.head(6).tolist()
    service = data.service.where(data.service.isin(common), "Khác").where(data.service_known, "Chưa xác định")
    counts = pd.crosstab(data[LABEL], service).reindex(columns=[*common, "Chưa xác định", "Khác"], fill_value=0)
    totals = counts.sum(axis=1)
    rows = counts.rename_axis(columns="service").reset_index().melt(
        id_vars=LABEL, var_name="service", value_name="flows")
    rows["label_flows"] = rows[LABEL].map(totals)
    return rows.assign(pct=rows.flows.div(rows.label_flows).mul(100))


def destination_ports(data):
    ports = data["id.resp_p"].value_counts().rename_axis("port").reset_index(name="flows")
    ports = ports.sort_values(["flows", "port"], ascending=[False, True], ignore_index=True)
    return ports.assign(pct=ports.flows.div(len(data)).mul(100),
                        cumulative_pct=ports.flows.cumsum().div(len(data)).mul(100))


def exploratory():
    from .visuals import eda_figures, extended_eda_figures

    data = read_d1()
    summary = shares(data)
    write_table(summary[["flows", "flows_pct"]].reset_index(), "b1_labels")
    proto = pd.crosstab(data[LABEL], data.proto)
    row_percent = proto.div(proto.sum(axis=1), axis=0) * 100
    write_table(proto.reset_index(), "b2_proto_counts")
    write_table(row_percent.reset_index(), "b2_proto_pct")
    scopes = [("D1", data), ("Bỏ DOS_SYN_Hping", data.loc[data[LABEL].ne("DOS_SYN_Hping")])]
    tcp = write_table(pd.DataFrame([
        {"scope": scope, "n": len(g), "tcp_n": int(g.proto.eq("tcp").sum()), "tcp_pct": g.proto.eq("tcp").mean()*100}
        for scope, g in scopes
    ]), "b2_tcp")
    records = []
    for label, group in data.groupby(LABEL):
        for col in ("fwd_pkts_tot", "bwd_pkts_tot"):
            q1, med, q3 = group[col].quantile([.25, .50, .75])
            records.append((label, col, len(group), q1, med, q3, q3-q1))
    write_table(pd.DataFrame(records, columns=[LABEL, "direction", "n", "q1", "median", "q3", "iqr"]), "b3_packets")
    eda_figures(data, summary, row_percent)
    durations = write_table(duration_by_label(data), "b4_duration")
    services = write_table(service_distribution(data), "b5_service")
    ports = write_table(destination_ports(data), "b7_ports")
    write_table(extended_eda_figures(data, durations, services, ports), "b6_hexbin")
    return tcp


def service_tables(data, reference_scope="D1"):
    counts = pd.crosstab(data[LABEL], data.service_known).reindex(index=LABELS, columns=[False, True], fill_value=0)
    detail = counts.rename(columns={False: "unknown", True: "known"})
    detail["all"] = detail.unknown + detail.known
    detail["retained_pct"] = detail.known.div(detail["all"].replace(0, np.nan)) * 100
    detail["full_pct"] = detail["all"].div(len(data) or np.nan) * 100
    detail["filtered_pct"] = detail.known.div(detail.known.sum() or np.nan) * 100
    scopes = [(reference_scope, data), ("Có tên", data.loc[data.service_known]),
              ("Chưa xác định", data.loc[~data.service_known])]
    rates = pd.DataFrame([{"scope": name, **kpis(group)} for name, group in scopes])
    return detail, rates


def service_shift(detail, rates):
    p = detail.full_pct.to_numpy() / 100
    q = detail.filtered_pct.to_numpy() / 100
    active = detail.loc[detail["all"].gt(0), ["unknown", "known"]]
    if len(active) > 1 and active.sum().gt(0).all():
        result = chi2_contingency(active.to_numpy(), correction=False)
        chi2, dof, pvalue = result.statistic, result.dof, result.pvalue
        v = np.sqrt(chi2 / active.to_numpy().sum())
        expected_min = result.expected_freq.min()
        expected_under_5 = int((result.expected_freq < 5).sum())
    else:
        chi2 = dof = pvalue = v = expected_min = expected_under_5 = np.nan
    lost = detail.index[detail.known.eq(0) & detail["all"].gt(0)].tolist()
    assert tvd(p, p) == 0 and jensenshannon(p, p, base=2) == 0
    return pd.DataFrame([{
        "tvd": tvd(p, q), "jsd_bits": jensenshannon(p, q, base=2)**2,
        "chi2": chi2, "df": dof, "p_value": pvalue, "cramers_v": v,
        "expected_min": expected_min, "expected_under_5": expected_under_5,
        "attack_delta_pp": rates.attack_pct.iloc[1] - rates.attack_pct.iloc[0],
        "lost_labels": ", ".join(lost),
    }])


def lorenz(values):
    ascending = np.sort(np.asarray(values, dtype=float))
    cum = np.r_[0., np.cumsum(ascending)]
    x = np.linspace(0, 1, len(cum))
    if cum[-1] == 0:
        return x, np.full_like(x, np.nan), np.nan
    y = cum / cum[-1]
    return x, y, 1 - np.trapezoid(y, x) * 2


def payload_scenarios(data):
    order = payload_order(data)
    full_payload = data[PAYLOAD].sum()
    records, concentration = [], []
    curves = {}
    for k in [k for k in KS if k < len(order)]:
        scenario = d4(order, k)
        grouped = scenario.groupby(LABEL)[PAYLOAD].agg(["size", "sum", "mean", "median", "std"])
        grouped = grouped.reindex(sorted(data[LABEL].unique()))
        grouped[["size", "sum"]] = grouped[["size", "sum"]].fillna(0)
        remaining_total = grouped["sum"].sum()
        grouped["share_pct"] = grouped["sum"].div(remaining_total or np.nan) * 100
        grouped["rank"] = grouped["sum"].where(grouped["size"].gt(0)).rank(method="min", ascending=False)
        if remaining_total == 0:
            grouped["rank"] = np.nan
        grouped["k"] = k
        grouped["n_remaining"] = len(scenario)
        grouped["original_payload"] = full_payload
        grouped["retained_payload"] = remaining_total
        records.append(grouped.rename_axis(LABEL).reset_index())
        x, y, gini = lorenz(scenario[PAYLOAD])
        concentration.append({"k": k, "n_remaining": len(scenario), "payload": remaining_total, "gini": gini})
        if k in (0, 1, 100, 500):
            curves[k] = (x, y)
    return pd.concat(records, ignore_index=True), pd.DataFrame(concentration), curves


def m1_to_m3():
    from .visuals import m123_figures, m1_d2_figure

    data = read_d1()
    base, compact = shares(data), shares(d2(data))
    write_table(base.reset_index(), "m1_share")
    rankcols = [f"{x}_rank" for x in METRICS]
    ranks = write_table(base[rankcols].reset_index(), "m1_rank")
    write_table(pd.DataFrame([
        {"unit_a": a[:-5], "unit_b": b[:-5], "kendall_tau_b": kendalltau(base[a], base[b]).statistic,
         "spearman": spearmanr(base[a], base[b]).statistic}
        for a, b in combinations(rankcols, 2)
    ]), "m1_agreement")
    shares_columns = [f"{x}_pct" for x in METRICS]
    delta = compact[shares_columns] - base[shares_columns]
    comparison = base.add_suffix("_D1").join(compact.add_suffix("_D2")).join(delta.add_suffix("_delta_pp"))
    write_table(comparison.reset_index(), "m1_d2")
    write_table(pd.DataFrame([
        {"metric": col[:-4], LABEL: delta[col].abs().idxmax(), "delta_pp": delta.loc[delta[col].abs().idxmax(), col]}
        for col in shares_columns
    ]), "m1_d2_max_delta")
    detail, rates = service_tables(data)
    write_table(detail.reset_index(), "m2_service")
    write_table(rates, "m2_rates")
    shift = write_table(service_shift(detail, rates), "m2_shift")
    scenarios, gini, curves = payload_scenarios(data)
    write_table(scenarios, "m3_scenarios")
    write_table(gini, "m3_gini")
    write_table(payload_order(data).head(max(KS))[["row_id", LABEL, PAYLOAD]], "m3_removed_order")
    compact_scenarios, compact_gini, _ = payload_scenarios(d2(data))
    write_table(compact_scenarios, "m3_scenarios_d2")
    write_table(compact_gini, "m3_gini_d2")
    m123_figures(base, rates, detail, scenarios, curves)
    m1_d2_figure(delta, len(data))
    return ranks, shift, gini


def correlation_table(data, method="spearman", reference_scope="D1"):
    rows = []
    full = data[CORR_COLUMNS].corr(method=method)
    groups = [(reference_scope, data), *list(data.groupby(LABEL, sort=True))]
    for label, group in groups:
        corr = full if label == reference_scope else group[CORR_COLUMNS].corr(method=method)
        for a, b in combinations(CORR_COLUMNS, 2):
            pair = group[[a, b]].dropna()
            n = len(pair)
            unique_a, unique_b = pair.nunique()
            reason = ("Dưới hai quan sát hợp lệ" if n < 2 else
                      "Có biến hằng" if min(unique_a, unique_b) < 2 else "")
            coefficient = np.nan if reason else corr.loc[a, b]
            rows.append((label, a, b, method, n, unique_a, unique_b, full.loc[a, b], coefficient,
                         coefficient - full.loc[a, b], n < 100, reason))
    return pd.DataFrame(rows, columns=[
        "scope", "a", "b", "method", "n", "unique_a", "unique_b", "overall",
        "coefficient", "delta", "small_group", "undefined_reason",
    ])


def duration_sample(data, scenario):
    if scenario == "T0":
        return data
    positive = data.loc[data.flow_duration.gt(0)]
    if scenario == "T1":
        return positive
    if scenario == "T2":
        return positive.assign(
            flow_pkts_per_sec=(positive.fwd_pkts_tot + positive.bwd_pkts_tot).div(positive.flow_duration))
    raise ValueError(f"Kịch bản thời lượng chưa được hỗ trợ: {scenario}")


def duration_sensitivity(data, t0_tables):
    samples = {scenario: duration_sample(data, scenario) for scenario in ("T1", "T2")}
    membership = pd.DataFrame({f"row_id_{scenario}": sample.row_id.to_numpy() for scenario, sample in samples.items()})
    if not membership.row_id_T1.equals(membership.row_id_T2):
        raise ValueError("T1 và T2 phải có cùng row_id.")
    corr = pd.concat([
        *(table.assign(scenario="T0") for table in t0_tables),
        *(correlation_table(sample, method).assign(scenario=scenario)
          for scenario, sample in samples.items() for method in ("spearman", "pearson")),
    ], ignore_index=True)
    keys = ["scope", "a", "b", "method"]
    wide = corr.pivot(index=keys, columns="scenario", values=["coefficient", "n"])
    estimates = wide["coefficient"].reindex(columns=DURATION_SCENARIOS).rename_axis(columns=None)
    counts = wide["n"].reindex(columns=DURATION_SCENARIOS).add_prefix("n_").rename_axis(columns=None)
    delta = estimates.join(counts).assign(delta_filter=lambda x: x.T1 - x.T0,
                                          delta_recalculated=lambda x: x.T2 - x.T1).reset_index()
    write_table(membership, "m4_duration_rows")
    write_table(corr, "m4_duration_corr")
    write_table(delta, "m4_duration_delta")
    return corr, delta


def ranked_corr(x, y):
    if x.min() == x.max() or y.min() == y.max():
        return np.nan
    ranked = rankdata(np.column_stack([x, y]), axis=0)
    centered = ranked - np.mean(ranked, axis=0)
    # Tránh khởi tạo nhiều luồng BLAS cho hai cột.
    a, b = centered.T
    return float(np.sum(a*b) / np.sqrt(np.sum(a*a) * np.sum(b*b)))


def bootstrap_delta(data, rounds=500, seed=42):
    rng = np.random.default_rng(seed)
    groups = [(label, group[["flow_duration", PAYLOAD]].to_numpy()) for label, group in data.groupby(LABEL)]
    delta = np.empty((rounds, len(groups)))
    for i in range(rounds):
        resampled = [values[rng.integers(len(values), size=len(values))] for _, values in groups]
        pooled = np.concatenate(resampled)
        overall = ranked_corr(*pooled.T)
        delta[i] = [ranked_corr(*sample.T) - overall for sample in resampled]
    rows = []
    for col, (label, values) in enumerate(groups):
        valid = delta[np.isfinite(delta[:, col]), col]
        lo, hi = np.quantile(valid, [.025, .975]) if len(valid) else (np.nan, np.nan)
        rows.append((label, len(values), rounds, len(valid), seed, lo, hi, len(values) < 100))
    return pd.DataFrame(rows, columns=["scope", "n", "rounds", "valid_rounds", "seed", "lo", "hi", "small_group"])


def m4():
    from .visuals import correlation_figures, m4_figures

    data = read_d1(["row_id", LABEL, *CORR_COLUMNS])
    corr = write_table(correlation_table(data), "m4_corr")
    pearson = write_table(correlation_table(data, "pearson"), "m4_pearson")
    boot = bootstrap_delta(data)
    pair = corr.loc[corr.a.eq("flow_duration") & corr.b.eq(PAYLOAD)]
    boot = boot.merge(pair[["scope", "a", "b", "overall", "coefficient", "delta"]], on="scope", validate="1:1")
    write_table(boot, "m4_bootstrap")
    m4_figures(corr, boot)
    sensitivity, changes = duration_sensitivity(data, (corr, pearson))
    correlation_figures(corr, pearson, sensitivity, changes, len(data))
    return boot
