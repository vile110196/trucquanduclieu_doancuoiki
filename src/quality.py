"""Hồ sơ nguồn, kiểm tra chất lượng và tiền xử lý tái lập."""

from hashlib import sha256
from zipfile import ZipFile

import numpy as np
import pandas as pd

from .preprocessing import (
    FIGURES, RAW, PARQUET, UCI, IDS, PORTS, CATEGORICAL, CORR_COLUMNS, KS, LABEL,
    LABELS, PAYLOAD, d2, d3, d4, d5, feature_columns, make_d1, normalize,
    payload_order, read_d1, read_raw, totals, write_table,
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


def describe_field(col):
    direction = {"fwd": "chiều đi", "bwd": "chiều về", "flow": "hai chiều"}
    prefix, _, stem = col.partition("_")
    side = direction.get(prefix, "")
    if col in PORTS:
        return "mã cổng", "Cổng nguồn" if col == PORTS[0] else "Cổng đích"
    if col in CATEGORICAL:
        return "danh mục", {"proto": "Giao thức", "service": "Dịch vụ quan sát", LABEL: "Nhãn luồng"}[col]
    if col == "flow_duration":
        return "giây", "Thời lượng luồng"
    if col.startswith(("active.", "idle.")):
        return "µs", "Thống kê thời gian " + ("hoạt động" if col.startswith("active") else "nhàn rỗi")
    if "iat." in col:
        return "µs", f"Khoảng thời gian giữa các gói {side}"
    if "ratio" in col:
        return "tỷ số", "Số gói chiều về chia cho số gói chiều đi"
    if "flag_count" in col:
        return "lần", f"Số lần quan sát cờ {stem.split('_')[0]} {side}"
    if "pkts_per_sec" in col:
        return "gói/giây", f"Tốc độ gói {side}"
    if col == "payload_bytes_per_second" or "bulk_rate" in col:
        return "byte/giây", f"Tốc độ tải dữ liệu {side}".strip()
    if "window_size" in col:
        return "byte", f"Kích thước cửa sổ TCP {side}"
    if "payload" in col or "header_size" in col or "_bytes" in col:
        return "byte", f"Thống kê kích thước {'tiêu đề' if 'header' in col else 'payload'} {side}".strip()
    return "gói", f"Thống kê số gói {side}".strip()


def understanding():
    from platform import python_version
    from importlib.metadata import version

    raw = normalize(read_raw())
    with ZipFile(RAW) as archive:
        member = archive.read("RT_IOT2022")
    write_table(pd.DataFrame([
        {"file": name, "bytes": len(content), "sha256": sha256(content).hexdigest(),
         "source": UCI, "license": "CC BY 4.0", "download_date": "Không rõ (bản được cung cấp)"}
        for name, content in ((RAW.name, RAW.read_bytes()), ("RT_IOT2022", member))
    ]), "sources")
    write_table(pd.DataFrame(
        [(i, *ref) for i, ref in enumerate(REFERENCES, 1)],
        columns=["id", "author", "title", "url"],
    ), "references")
    packages = ("numpy", "pandas", "scipy", "matplotlib", "pyarrow", "streamlit",
                "plotly", "nbclient", "nbformat", "ipykernel")
    write_table(pd.DataFrame(
        [("python", python_version()), *((name, version(name)) for name in packages)],
        columns=["package", "version"],
    ), "environment")
    records = []
    for col in [*feature_columns(raw), LABEL]:
        unit, meaning = describe_field(col)
        records.append({
            "field": col, "role": "Nhãn" if col == LABEL else "Mã cổng" if col in PORTS else "Đặc trưng",
            "dtype": str(raw[col].dtype), "unit": unit, "description": meaning,
            "distinct": raw[col].nunique(), "example": raw[col].iloc[0],
        })
    write_table(pd.DataFrame(records), "dictionary")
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


def quality_assessment():
    from .visuals import diagnostics

    raw = read_raw()
    data = normalize(raw)
    before = profile(raw.rename(columns={"Unnamed: 0": "source_index"}))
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
    outlier_profiles(data)
    diagnostics(data)
    return pd.DataFrame(checks.items(), columns=["check", "value"])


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
        pd.testing.assert_frame_equal(pd.read_parquet(pending), d1, check_dtype=False)
        assert d1.row_id.is_unique and d1.row_id.notna().all()
        assert len(d1) == len(raw)
        pending.replace(PARQUET)
    finally:
        pending.unlink(missing_ok=True)
    restored = read_d1()
    after = profile(restored)
    write_table(after, "quality_after")
    compact, known = d2(restored), d3(restored)
    order = payload_order(restored)
    log = d5(restored, ["flow_duration", PAYLOAD, "fwd_pkts_tot", "bwd_pkts_tot"])
    versions = [("D1", restored), ("D2", compact), ("D3", known), ("D5", log)]
    versions.extend((f"D4({k})", d4(order, k)) for k in KS)
    versions_table = pd.DataFrame(
        [{"version": "D0", **totals(d1), "columns": raw.shape[1] - 1},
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
    speed = restored[PAYLOAD].div(restored.flow_duration.where(restored.flow_duration.gt(0)))
    comparable = speed.notna()
    exact_speed = np.isclose(speed[comparable], restored.loc[comparable, "payload_bytes_per_second"], atol=1e-6)
    write_table(pd.DataFrame([{
        "speed": "payload_bytes_per_second", "comparable_rows": int(comparable.sum()),
        "undefined_duration_zero": int((~comparable).sum()), "close_rows": int(exact_speed.sum()),
    }]), "rate_check")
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
