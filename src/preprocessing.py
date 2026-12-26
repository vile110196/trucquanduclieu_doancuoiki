"""Đọc RT-IoT2022 và xây dựng các tập phân tích D0–D5."""

from collections import Counter
from csv import reader
from io import TextIOWrapper
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from .schema import RAW_COLUMNS

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/rt-iot2022.zip"
PARQUET = ROOT / "data/processed/flows.parquet"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
FIGURE_PREVIEWS = ROOT / ".verification" / "figure-previews"
LABEL = "Attack_type"
PAYLOAD = "flow_pkts_payload.tot"
NORMAL = ("Thing_Speak", "MQTT_Publish", "Wipro_bulb")
ATTACK = (
    "DOS_SYN_Hping", "ARP_poisioning", "NMAP_UDP_SCAN", "NMAP_XMAS_TREE_SCAN",
    "NMAP_OS_DETECTION", "NMAP_TCP_scan", "DDOS_Slowloris",
    "Metasploit_Brute_Force_SSH", "NMAP_FIN_SCAN",
)
LABELS = sorted((*NORMAL, *ATTACK))
RARE = ("NMAP_FIN_SCAN", "Metasploit_Brute_Force_SSH")
CATEGORICAL = ["proto", "service", LABEL]
IDS = ["source_index", "row_id"]
PORTS = ["id.orig_p", "id.resp_p"]
CORR_NAMES = {
    "flow_duration": "Thời lượng", "fwd_pkts_tot": "Gói đi", "bwd_pkts_tot": "Gói về",
    PAYLOAD: "Payload", "flow_iat.avg": "IAT TB", "flow_pkts_per_sec": "Gói/giây",
}
CORR_COLUMNS = list(CORR_NAMES)
KS = (0, 1, 5, 10, 50, 100, 500)
UCI = "https://archive.ics.uci.edu/dataset/942/rt-iot2022"


def write_table(data, name):
    RESULTS.mkdir(parents=True, exist_ok=True)
    data.to_csv(RESULTS / f"{name}.csv", index=False, encoding="utf-8-sig")
    return data


def read_table(name):
    return pd.read_csv(RESULTS / f"{name}.csv")


def check_columns(header, expected=RAW_COLUMNS):
    names = [str(name).strip() for name in header]
    names = ["source_index" if name in ("", "Unnamed: 0") else name for name in names]
    counts = Counter(names)
    issues = [
        *(("missing", name, 0) for name in expected if name not in counts),
        *(("extra", name, count) for name, count in counts.items() if name not in expected),
        *(("duplicate", name, count) for name, count in counts.items() if count > 1),
    ]
    write_table(pd.DataFrame(issues, columns=["issue", "column", "occurrences"]), "schema_errors")
    if issues:
        raise ValueError("Tiêu đề CSV cần rà soát. Xem results/schema_errors.csv.")
    return names


def read_raw():
    with ZipFile(RAW) as archive:
        with TextIOWrapper(archive.open("RT_IOT2022"), encoding="utf-8-sig", newline="") as source:
            names = check_columns(next(reader(source), []))
        with archive.open("RT_IOT2022") as source:
            raw = pd.read_csv(source, header=0, names=names, encoding="utf-8-sig",
                              float_precision="round_trip")
    raw = raw.loc[:, list(RAW_COLUMNS)]
    raw.insert(0, "row_id", np.arange(len(raw)))
    return raw


def feature_columns(frame):
    return [
        c for c in frame if c not in (*IDS, LABEL, "is_attack", "service_known", "packets")
        and not c.startswith("log1p_")
    ]


def normalize(raw):
    ordered = ("row_id", *RAW_COLUMNS)
    names = check_columns(raw.columns, ordered)
    data = raw.set_axis(names, axis="columns").loc[:, list(ordered)].copy()
    errors = []
    for col in data.columns:
        original = data[col]
        if col in CATEGORICAL:
            data[col] = original.astype("string").str.strip()
            continue
        converted = pd.to_numeric(original, errors="coerce")
        invalid = original.notna() & converted.isna()
        data[col] = converted
        errors.extend(
            (rid, col, str(value), "Sai kiểu số")
            for rid, value in zip(data.loc[invalid, "row_id"], original[invalid])
        )
    invalid_labels = ~data[LABEL].isin(LABELS)
    errors.extend(
        (rid, LABEL, str(value), "Nhãn ngoài danh sách")
        for rid, value in zip(data.loc[invalid_labels, "row_id"], data.loc[invalid_labels, LABEL])
    )
    invalid_keys = data.row_id.isna() | data.row_id.duplicated(keep=False)
    errors.extend((rid, "row_id", str(rid), "Khóa trùng hoặc rỗng") for rid in data.row_id[invalid_keys])
    write_table(pd.DataFrame(errors, columns=["row_id", "field", "raw_value", "reason"]), "input_errors")
    if errors or set(data[LABEL]) != set(LABELS):
        raise ValueError("Đầu vào cần rà soát. Xem results/input_errors.csv và danh sách nhãn.")
    return data


def service_known(data):
    return data.service.notna() & ~data.service.isin(["", "-"])


def make_d1(data):
    return data.assign(
        is_attack=~data[LABEL].isin(NORMAL),
        service_known=service_known(data),
        packets=data.fwd_pkts_tot + data.bwd_pkts_tot,
    )


def d2(data):
    return data.drop_duplicates([*feature_columns(data), LABEL], keep="first")


def d3(data):
    return data.loc[data.service_known]


def payload_order(data):
    return data.sort_values([PAYLOAD, "row_id"], ascending=[False, True])


def d4(ordered, k):
    if k < 0 or k >= len(ordered):
        raise ValueError("Cần 0 ≤ k < số luồng.")
    return ordered.iloc[k:]


def d5(data, columns):
    return data.assign(**{f"log1p_{c}": np.log1p(data[c]) for c in columns})


def read_d1(columns=None):
    return pd.read_parquet(PARQUET, columns=columns)


def totals(data):
    return {
        "flows": len(data), "labels": data[LABEL].nunique(),
        "attacks": int(data.is_attack.sum()), "known": int(data.service_known.sum()),
        "packets": int(data.packets.sum()), "payload": int(data[PAYLOAD].sum()),
    }
