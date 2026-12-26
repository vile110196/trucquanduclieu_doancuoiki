"""Hồ sơ nguồn, kiểm tra chất lượng và tiền xử lý tái lập."""

from hashlib import sha256
from zipfile import ZipFile

import numpy as np
import pandas as pd

from .preprocessing import (
    ATTACK, RAW, PARQUET, UCI, IDS, PORTS, CATEGORICAL, KS, LABEL,
    LABELS, PAYLOAD, d2, d3, d4, d5, feature_columns, make_d1, normalize,
    payload_order, read_raw, totals, write_table,
)

REFERENCES = [
    ("Sharmila & Nagapadma", "RT-IoT2022, DOI 10.24432/C5P338", UCI),
    ("supplejade", "RT-IoT2022 (Real Time Internet Of Things)", "https://www.kaggle.com/datasets/supplejade/rt-iot2022real-time-internet-of-things"),
    ("Sharmila & Nagapadma", "Quantized autoencoder (QAE) intrusion detection system", "https://doi.org/10.1186/s42400-023-00178-5"),
    ("A. Sriram", "Ajay Sriram RT-IoT2022", "https://www.kaggle.com/code/ajaysriram49/ajay-sriram-rt-iot2022"),
    ("D. Mukherjee", "Debdutta Mukherjee RT-IoT2022", "https://www.kaggle.com/code/debduttamukherjee/debdutta-mukherjee-rt-iot2022"),
    ("fiverrproject", "RT_IoT(CPS)", "https://www.kaggle.com/code/fiverrproject/rt-iot-cps"),
    ("S. Saxena", "SPARSH_SAXENA_RT_IOT2022", "https://www.kaggle.com/code/sparshsaxena511/sparsh-saxena-rt-iot2022"),
    ("SciPy", "Kendall τ-b", "https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.kendalltau.html"),
    ("SciPy", "Spearman ρ", "https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.spearmanr.html"),
    ("SciPy", "Jensen–Shannon", "https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.distance.jensenshannon.html"),
    ("SciPy", "Cramér’s V", "https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.contingency.association.html"),
    ("SciPy", "Phân phối siêu bội", "https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.hypergeom.html"),
]


STATISTICS = {
    "min": "Tối thiểu", "max": "Tối đa", "avg": "Trung bình",
    "std": "Độ lệch chuẩn", "tot": "Tổng",
}


def describe_field(col):
    prefix, _, stem = col.partition("_")
    side = {"fwd": "chiều đi", "bwd": "chiều về", "flow": "hai chiều"}.get(prefix, "")
    statistic = STATISTICS.get(col.replace(".", "_").rsplit("_", 1)[-1], "")
    definition_status = "Nhận diện theo tên và mô tả biến"
    if col in PORTS:
        group, unit = "Cổng", "mã cổng"
        quantity = "Cổng nguồn" if col == PORTS[0] else "Cổng đích"
    elif col in CATEGORICAL:
        group, unit = "Danh mục", "danh mục"
        quantity = {"proto": "Giao thức", "service": "Dịch vụ quan sát", LABEL: "Nhãn luồng"}[col]
    elif col == "flow_duration":
        group, unit, quantity = "Thời gian", "giây", "Thời lượng luồng"
    elif col.startswith(("active.", "idle.")) or "iat." in col:
        group, unit = "Thời gian", "µs"
        quantity = ("Thời gian hoạt động" if col.startswith("active.") else
                    "Thời gian nhàn rỗi" if col.startswith("idle.") else "Khoảng thời gian giữa các gói")
    elif "flag_count" in col:
        group, unit, quantity = "Cờ TCP", "lần", f"Số lần quan sát cờ TCP {stem.split('_')[0]}"
    elif "window_size" in col:
        group, unit = "Cửa sổ TCP", "byte"
        quantity = "Kích thước cửa sổ TCP lúc đầu" if "init_" in col else "Kích thước cửa sổ TCP lần cuối"
        definition_status = "Chưa xác nhận cách áp hệ số TCP Window Scale"
    elif "bulk_" in col or "subflow_" in col:
        group = "Bulk" if "bulk_" in col else "Subflow"
        unit = "byte" if col.endswith("_bytes") else "gói" if not col.endswith("_rate") else "chưa xác nhận"
        quantity = f"Giá trị {stem}"
        definition_status = "Chưa xác nhận công thức tổng hợp của bộ trích xuất"
    elif "pkts_per_sec" in col or col == "payload_bytes_per_second":
        group = "Tốc độ"
        unit, quantity = ("gói/giây", "Tốc độ gói") if "pkts_per_sec" in col else ("byte/giây", "Tốc độ payload")
        side = side or "hai chiều"
    elif "header_size" in col or "pkts_payload" in col:
        group = "Tiêu đề gói" if "header_size" in col else "Payload"
        unit, quantity = "byte", f"Kích thước {group.lower()}"
    elif col == "down_up_ratio":
        group, unit, quantity = "Tỷ số", "tỷ số", "Số gói chiều về chia cho số gói chiều đi"
    else:
        group, unit = "Số gói", "gói"
        quantity = "Số gói có dữ liệu" if "data_pkts" in col else "Số gói"
        if statistic == "Tổng":
            quantity = quantity.replace("Số ", "", 1)
    description = f"{statistic} {quantity.lower()}" if statistic else quantity
    return {"group": group, "unit": unit, "description": f"{description} {side}".strip(),
            "direction": side, "statistic": statistic, "definition_status": definition_status}


def understanding():
    from platform import python_version
    from importlib.metadata import version

    with ZipFile(RAW) as archive:
        member = archive.read("RT_IOT2022")
    write_table(pd.DataFrame([
        {"file": name, "bytes": len(content), "sha256": sha256(content).hexdigest(),
         "source": UCI, "license": "CC BY 4.0", "download_date": "Không rõ (bản được cung cấp)"}
        for name, content in ((RAW.name, RAW.read_bytes()), ("RT_IOT2022", member))
    ]), "sources")
    raw = normalize(read_raw())
    write_table(pd.DataFrame(
        [(i, *ref) for i, ref in enumerate(REFERENCES, 1)],
        columns=["id", "author", "title", "url"],
    ), "references")
    packages = ("numpy", "pandas", "scipy", "matplotlib", "pyarrow", "streamlit",
                "plotly", "nbclient", "nbformat", "ipykernel", "python-docx", "reportlab")
    write_table(pd.DataFrame(
        [("python", python_version()), *((name, version(name)) for name in packages)],
        columns=["package", "version"],
    ), "environment")
    records = []
    for col in [*feature_columns(raw), LABEL]:
        records.append({
            "field": col, "role": "Nhãn" if col == LABEL else "Mã cổng" if col in PORTS else "Đặc trưng",
            "dtype": str(raw[col].dtype), **describe_field(col),
            "distinct": raw[col].nunique(), "example": raw[col].iloc[0],
        })
    dictionary = write_table(pd.DataFrame(records), "dictionary")
    write_table(dictionary.groupby("group", sort=True).size().rename("fields").reset_index(), "dictionary_groups")
    labels = raw[LABEL].value_counts().rename_axis(LABEL).reset_index(name="flows")
    write_table(labels, "source_labels")
    return labels


def profile(data):
    records = []
    for col in data:
        series = data[col]
        record = {"field": col, "dtype": str(series.dtype), "missing": int(series.isna().sum()),
                  "distinct": series.nunique()}
        if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
            record.update(infinite=int(np.isinf(series).sum()), negative=int(series.lt(0).sum()),
                          zero=int(series.eq(0).sum()), minimum=series.min(), maximum=series.max())
        elif not pd.api.types.is_bool_dtype(series):
            record.update(empty=int(series.str.strip().eq("").sum()), dash=int(series.str.strip().eq("-").sum()),
                          untrimmed=int(series.ne(series.str.strip()).sum()))
        records.append(record)
    return pd.DataFrame(records).fillna("")


def audit_duplicates(data):
    features = feature_columns(data)
    touched = data.loc[data.duplicated(features, keep=False)]
    exact = touched.groupby([*features, LABEL], sort=False, dropna=False).row_id.transform("first")
    repeats = touched.loc[touched.row_id.ne(exact), [*IDS, LABEL]].assign(first_row_id=exact)
    groups = touched.groupby(features, dropna=False, sort=False)
    conflicts = touched.loc[groups[LABEL].transform("nunique").gt(1), [*IDS, LABEL]].assign(
        feature_group_first_row_id=groups.row_id.transform("first"))
    write_table(repeats, "duplicates")
    write_table(conflicts, "conflicts")
    flagged = data[[LABEL, "proto"]].assign(duplicate=data.row_id.isin(repeats.row_id))
    for groups, filename in [(LABEL, "duplicates_by_label"), ([LABEL, "proto"], "duplicates_by_protocol")]:
        counts = flagged.groupby(groups, sort=True, dropna=False).duplicate.agg(
            rows="size", duplicate_rows="sum").reset_index()
        write_table(counts.assign(duplicate_pct=counts.duplicate_rows.div(counts.rows).mul(100)), filename)
    return len(repeats), int(data.duplicated(features).sum()), len(conflicts), conflicts.feature_group_first_row_id.nunique()


def validity(data):
    check = {}
    for col in PORTS:
        check[f"Cổng ngoài miền hoặc không nguyên ({col})"] = ~data[col].between(0, 65535) | data[col].mod(1).ne(0)
    for col in [c for c in feature_columns(data) if "_pkts_tot" in c or "_data_pkts_tot" in c]:
        check[f"Số gói không hợp lệ ({col})"] = data[col].lt(0) | data[col].mod(1).ne(0)
    check["Thời lượng không hợp lệ"] = ~np.isfinite(data.flow_duration) | data.flow_duration.lt(0)
    check["Payload không hợp lệ"] = ~np.isfinite(data[PAYLOAD]) | data[PAYLOAD].lt(0)
    check["Payload tổng khác tổng hai chiều"] = ~np.isclose(
        data[PAYLOAD], data["fwd_pkts_payload.tot"] + data["bwd_pkts_payload.tot"], rtol=0, atol=1e-8)
    issues = pd.DataFrame(check).assign(row_id=data.row_id).melt("row_id", var_name="issue")
    write_table(issues.loc[issues.value, ["row_id", "issue"]], "invalid_rows")
    return {issue: int(mask.sum()) for issue, mask in check.items()}


def outlier_profiles(data):
    continuous = data.select_dtypes(include="float").columns.difference(PORTS).tolist()
    for col in ("flow_duration", PAYLOAD):
        if col not in continuous:
            continuous.append(col)
    groups = [("D1", data), *list(data.groupby(LABEL, sort=True))]
    rows = []
    for label, group in groups:
        values = group[continuous]
        quantiles = values.quantile([.25, .50, .75, .95, .99])
        iqr = quantiles.loc[.75] - quantiles.loc[.25]
        lower = quantiles.loc[.25] - 1.5 * iqr
        upper = quantiles.loc[.75] + 1.5 * iqr
        std = values.std()
        z = (values - values.mean()).div(std.where(std.gt(0)))
        block = pd.DataFrame({
            "scope": label, "n": len(group), "q1": quantiles.loc[.25],
            "median": quantiles.loc[.50], "q3": quantiles.loc[.75],
            "p95": quantiles.loc[.95], "p99": quantiles.loc[.99],
            "max": values.max(), "std_sample": std, "skew": values.skew(),
            "excess_kurtosis": values.kurt(), "iqr": iqr, "lower": lower, "upper": upper,
            "iqr_flags": (values.lt(lower) | values.gt(upper)).sum(),
            "z_flags": z.abs().gt(3).sum().where(std.gt(0)),
            "iqr_degenerate": iqr.eq(0),
            "action": "Giữ bản ghi và rà soát độ nhạy",
        }).rename_axis("field").reset_index()
        rows.append(block)
    return write_table(pd.concat(rows, ignore_index=True), "outliers")


def descriptive_stats(data):
    numeric = [col for col in feature_columns(data.select_dtypes(include="number")) if col not in PORTS]
    values = data[numeric]
    quantiles = values.quantile([.25, .50, .75, .95, .99])
    return pd.DataFrame({
        "n": values.count(), "missing": values.isna().sum(),
        "mean": values.mean(), "var_sample": values.var(), "std_sample": values.std(),
        "min": values.min(), "q1": quantiles.loc[.25], "median": quantiles.loc[.50],
        "q3": quantiles.loc[.75], "max": values.max(), "iqr": quantiles.loc[.75] - quantiles.loc[.25],
        "p95": quantiles.loc[.95], "p99": quantiles.loc[.99],
        "skew": values.skew(), "excess_kurtosis": values.kurt(),
    }).rename_axis("field").reset_index()


def duration_profile(data):
    counts = data[[LABEL, "flow_duration"]].assign(
        zero=data.flow_duration.eq(0), positive=data.flow_duration.gt(0)
    ).groupby(LABEL, sort=True).agg(
        rows=("flow_duration", "size"), zero_rows=("zero", "sum"), positive_rows=("positive", "sum")
    ).reset_index()
    return counts.assign(zero_pct=counts.zero_rows.div(counts.rows).mul(100),
                         positive_pct=counts.positive_rows.div(counts.rows).mul(100))


def quality_assessment():
    from .preprocessing import read_table
    from .visuals import diagnostics, quality_figures

    raw = read_raw()
    data = normalize(raw)
    before = profile(raw)
    write_table(before, "quality_before")
    exact, feature_only, conflict_rows, conflict_groups = audit_duplicates(data)
    checks = validity(data)
    checks.update({
        "rows": len(data), "raw_columns": raw.shape[1] - 1, "source_index_distinct": data.source_index.nunique(),
        "exact_duplicate_rows": exact, "feature_only_duplicate_rows": feature_only,
        "conflict_rows": conflict_rows, "conflict_groups": conflict_groups,
        "service_dash": int(data.service.eq("-").sum()), "zero_duration": int(data.flow_duration.eq(0).sum()),
    })
    write_table(pd.DataFrame(checks.items(), columns=["check", "value"]), "quality_checks")
    outliers = outlier_profiles(data)
    write_table(descriptive_stats(data), "descriptive_stats")
    durations = write_table(duration_profile(data), "zero_duration")
    diagnostics(data)
    quality_figures(before, checks, read_table("duplicates_by_label"), outliers, durations)
    return pd.DataFrame(checks.items(), columns=["check", "value"])


def reconcile_d0_d1(raw, restored):
    labels = raw[LABEL].astype("string").str.strip()
    services = raw.service.astype("string").str.strip()
    d0_counts = {
        "flows": len(raw),
        "labels": labels.nunique(),
        "attacks": int(labels.isin(ATTACK).sum()),
        "known": int((services.notna() & ~services.isin(["", "-"])).sum()),
        "packets": (pd.to_numeric(raw.fwd_pkts_tot) + pd.to_numeric(raw.bwd_pkts_tot)).sum(),
        "payload": pd.to_numeric(raw[PAYLOAD]).sum(),
    }
    d1_counts = totals(restored)
    d1_counts.update(packets=restored.packets.sum(), payload=restored[PAYLOAD].sum())
    comparison = pd.DataFrame({"D0": d0_counts, "D1": d1_counts})
    comparison["match"] = comparison.D0.eq(comparison.D1)
    write_table(comparison.rename_axis("metric").reset_index(), "d0_d1_check")
    if not comparison.match.all():
        fields = ", ".join(comparison.index[~comparison.match])
        raise ValueError(f"D0 và D1 khác nhau ở {fields}. Xem results/d0_d1_check.csv.")
    return d0_counts


RATE_RTOL = 1e-5
RATE_ATOL = 1e-6


def rate_measurements(data):
    duration = data.flow_duration
    positive = duration.where(duration.gt(0))
    bands = pd.cut(duration, [-np.inf, 0, .001, 1, np.inf],
                   labels=["0 giây", "Đến 1 ms", "Trên 1 ms đến 1 giây", "Trên 1 giây"])
    frames = []
    for name, numerator in (("payload_bytes_per_second", data[PAYLOAD]),
                            ("flow_pkts_per_sec", data.fwd_pkts_tot + data.bwd_pkts_tot)):
        original = data[name]
        calculated = numerator.div(positive)
        error = calculated.sub(original).abs()
        comparable = calculated.notna() & original.notna()
        close = pd.Series(np.isclose(calculated, original, rtol=RATE_RTOL, atol=RATE_ATOL),
                          index=data.index, dtype="boolean").where(comparable)
        frames.append(data[["row_id", LABEL]].assign(
            speed=name, duration_band=bands, original=original, calculated=calculated,
            abs_error=error, relative_error=error.div(original.abs().where(original.ne(0))),
            comparable=comparable, zero_duration=duration.eq(0), close=close,
        ))
    return pd.concat(frames, ignore_index=True)


def summarize_rates(rows, group):
    return rows.groupby(group, observed=True, sort=False).agg(
        rows=("row_id", "size"), comparable_rows=("comparable", "sum"),
        undefined_duration_zero=("zero_duration", "sum"), close_rows=("close", "sum"),
        mean_abs_error=("abs_error", "mean"), max_abs_error=("abs_error", "max"),
        mean_relative_error=("relative_error", "mean"),
    ).reset_index().assign(
        different_rows=lambda table: table.comparable_rows - table.close_rows,
        rtol=RATE_RTOL, atol=RATE_ATOL,
    )


def preprocessing():
    raw = read_raw()
    data = normalize(raw)
    failed = validity(data)
    numeric = data.select_dtypes(include="number")
    if any(failed.values()) or numeric.isna().any().any() or not np.isfinite(numeric).all().all():
        raise ValueError("Rà soát ô thiếu và miền giá trị trong kết quả chất lượng trước khi xuất D1.")
    d1 = make_d1(data)
    PARQUET.parent.mkdir(parents=True, exist_ok=True)
    pending = PARQUET.with_suffix(".pending.parquet")
    try:
        d1.to_parquet(pending, index=False, engine="pyarrow")
        restored = pd.read_parquet(pending)
        pd.testing.assert_frame_equal(restored, d1, check_dtype=False)
        if not restored.row_id.is_unique or restored.row_id.isna().any():
            raise ValueError("Khóa row_id của D1 phải đầy đủ và duy nhất.")
        d0_counts = reconcile_d0_d1(raw, restored)
        pending.replace(PARQUET)
    finally:
        pending.unlink(missing_ok=True)
    after = profile(restored)
    write_table(after, "quality_after")
    compact, known = d2(restored), d3(restored)
    order = payload_order(restored)
    log = d5(restored, ["flow_duration", PAYLOAD, "fwd_pkts_tot", "bwd_pkts_tot"])
    versions = [("D1", restored), ("D2", compact), ("D3", known), ("D5", log)]
    versions.extend((f"D4({k})", d4(order, k)) for k in KS)
    versions_table = pd.DataFrame(
        [{"version": "D0", **d0_counts, "columns": raw.shape[1] - 1},
         *({"version": name, **totals(frame), "columns": frame.shape[1]} for name, frame in versions)]
    )
    write_table(versions_table, "versions")
    modeled = feature_columns(restored)
    constant = [c for c in modeled if restored[c].nunique(dropna=False) == 1]
    identical = [(a, b) for i, a in enumerate(modeled) for b in modeled[:i]
                 if restored[a].dtype.kind == restored[b].dtype.kind and restored[a].equals(restored[b])]
    write_table(pd.DataFrame(
        [*(("Hằng", c, "", "Giữ dữ liệu gốc; cặp tương quan có biến hằng để trống") for c in constant),
         *(("Giống nhau", a, b, "Giữ để truy vết; tránh diễn giải như hai tín hiệu độc lập") for a, b in identical),
         ("Tổng", PAYLOAD, "fwd_pkts_payload.tot + bwd_pkts_payload.tot", "Đối chiếu tổng hai chiều"),
         ("Tổng", "packets", "fwd_pkts_tot + bwd_pkts_tot", "Dùng cho M1; M4 xét từng chiều"),
         ("Định danh", "id.orig_p / id.resp_p", "source_index / row_id", "Dùng kiểm tra; loại khỏi ngoại lai và tương quan")],
        columns=["check", "field", "related", "decision"],
    ), "column_checks")
    rates = rate_measurements(restored)
    write_table(summarize_rates(rates, "speed"), "rate_check")
    write_table(summarize_rates(rates, ["speed", LABEL, "duration_band"]), "rate_by_label")
    trimmed = pd.DataFrame({col: raw[col].astype("string").ne(data[col]) for col in CATEGORICAL})
    n = len(restored)
    change_rows = [
        ("1. Đầu vào", "row_id", "Khóa duy nhất theo vị trí dòng", n, n, n, "quality_checks.csv"),
        ("2. Kiểu", "Trường số và danh mục", "Chuẩn hóa khoảng trắng và rà lỗi ép kiểu", n, n, int(trimmed.any(axis=1).sum()), "input_errors.csv"),
        ("3. Thiếu", "service", "Giữ dấu - và tạo service_known", n, n, n-len(known), "quality_before.csv"),
        ("4. Trùng", "83 đặc trưng + nhãn", "Tạo D2, giữ lần đầu", n, len(compact), n-len(compact), "duplicates.csv"),
        ("5. Hợp lệ", "Cổng, gói, payload, thời lượng", "Kiểm tra miền và tổng hai chiều", n, n, sum(failed.values()), "invalid_rows.csv"),
        ("6. Ngoại lai", "Biến liên tục", "Cờ IQR và Z-score, giữ nguyên dòng", n, n, 0, "outliers.csv"),
        ("7. Phân phối", "Thời lượng, payload, gói", "Thêm cột log1p trong D5 để vẽ", n, n, n, "../figures/diagnostic_hist.png"),
        ("8. Biến dẫn xuất", "is_attack / service_known / packets", "So sánh theo nhãn, dịch vụ và đơn vị", n, n, n, "column_checks.csv"),
        ("9. Đọc lại", "flows.parquet", "Đối chiếu mọi giá trị trước và sau khi lưu", n, n, 0, "quality_after.csv"),
    ]
    write_table(pd.DataFrame(change_rows, columns=[
        "step", "field", "reason", "before_rows", "after_rows", "affected_rows", "evidence"
    ]), "changes")
    return versions_table
