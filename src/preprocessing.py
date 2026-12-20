"""Đọc RT-IoT2022 và xây dựng các tập phân tích D0–D5."""

from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/rt-iot2022.zip"
PARQUET = ROOT / "data/processed/flows.parquet"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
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
CORR_COLUMNS = [
    "flow_duration", "fwd_pkts_tot", "bwd_pkts_tot", PAYLOAD,
    "flow_iat.avg", "flow_pkts_per_sec",
]
KS = (0, 1, 5, 10, 50, 100, 500)
UCI = "https://archive.ics.uci.edu/dataset/942/rt-iot2022"


def write_table(data, name):
    RESULTS.mkdir(parents=True, exist_ok=True)
    data.to_csv(RESULTS / f"{name}.csv", index=False, encoding="utf-8-sig")
    return data


def read_table(name):
    return pd.read_csv(RESULTS / f"{name}.csv")


def read_raw():
    if not RAW.is_file():
        raise FileNotFoundError("Chưa có data/raw/rt-iot2022.zip. Tải bộ dữ liệu theo hướng dẫn trong README.md.")
    with ZipFile(RAW) as archive, archive.open("RT_IOT2022") as source:
        raw = pd.read_csv(source, float_precision="round_trip")
    raw.insert(0, "row_id", np.arange(len(raw)))
    return raw


def feature_columns(frame):
    return [
        c for c in frame if c not in (*IDS, LABEL, "is_attack", "service_known", "packets")
        and not c.startswith("log1p_")
    ]


def normalize(raw):
    data = raw.copy()
    data.columns = data.columns.str.strip()
    data = data.rename(columns={"Unnamed: 0": "source_index"})
    expected = set([*IDS, *CATEGORICAL, *PORTS, *CORR_COLUMNS])
    if not expected.issubset(data.columns) or not data.columns.is_unique or len(data.columns) != 86:
        raise ValueError("Lược đồ đầu vào thay đổi. Kiểm tra tệp gốc trước khi tiếp tục.")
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
