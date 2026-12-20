"""Đối chiếu kết quả thực nghiệm và năm nhóm ca kiểm thử dashboard."""

from contextlib import contextmanager
import json
from unittest.mock import patch

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from src.preprocessing import LABEL, RARE, ROOT, read_d1, read_table, write_table
from src.quality import validity
from src.sampling import threshold


def verify_results():
    flows = read_d1()
    input_summary = read_table("quality_checks").set_index("check").value
    assert flows.row_id.is_unique and flows.row_id.tolist() == list(range(123117))
    assert len(read_table("dictionary")) == 84
    for name, expected in {
        "source_index_distinct": 94659, "exact_duplicate_rows": 5195, "feature_only_duplicate_rows": 5202,
        "conflict_groups": 6, "conflict_rows": 128, "service_dash": 102861, "zero_duration": 15981,
    }.items():
        assert input_summary[name] == expected, (name, input_summary[name], expected)
    payload_flags = read_table("outliers").query("scope == 'D1' and field == 'flow_pkts_payload.tot'").iloc[0]
    assert (payload_flags.q1, payload_flags.q3, payload_flags.iqr_flags, payload_flags.z_flags) == (120, 120, 28455, 79)
    shuffled = flows.iloc[[1, 0]].reset_index(drop=True)
    shuffled.loc[0, "id.orig_p"] = 65536
    with patch("src.quality.write_table") as audit_log:
        validity(shuffled)
    assert audit_log.call_args.args[1] == "invalid_rows"
    assert audit_log.call_args.args[0].row_id.tolist() == [1]
    versions = read_table("versions").set_index("version")
    assert tuple(versions.loc["D1", ["flows", "labels", "attacks", "packets", "payload"]]) == (123117, 12, 110610, 514424, 90431554)
    assert versions.loc["D2", "flows"] == 117922
    assert versions.loc["D3", "flows"] == 20256
    assert versions.loc["D5", "flows"] == 123117
    rank = read_table("m1_share").set_index(LABEL)
    assert rank.flows.idxmax() == "DOS_SYN_Hping"
    assert rank.payload.idxmax() == "ARP_poisioning"
    for col in ("flows_pct", "packets_pct", "payload_pct"):
        assert np.isclose(rank[col].sum(), 100)
    shift = read_table("m2_shift").iloc[0]
    np.testing.assert_allclose([shift.tvd, shift.jsd_bits, shift.cramers_v], [.8216, .6384, .9735], atol=.0001)
    rates = read_table("m2_rates").set_index("scope")
    assert rates.loc["Có tên", ["n", "attacks"]].tolist() == [20256, 7956]
    assert np.isclose(shift.attack_delta_pp, rates.loc["Có tên", "attack_pct"] - rates.loc["D1", "attack_pct"])
    gini = read_table("m3_gini").set_index("k")
    assert list(gini.n_remaining) == list(123117 - gini.index)
    np.testing.assert_allclose(gini.loc[[0, 1]].gini, [.8519, .8257], atol=.0001)
    mqtt = read_table("m3_scenarios").loc[lambda rows: rows[LABEL].eq("MQTT_Publish")].set_index("k")
    assert mqtt.loc[[0, 1], "rank"].tolist() == [2, 5]
    assert mqtt.loc[[0, 1], "median"].tolist() == [114, 114]
    assert len(read_table("m4_corr")) == 195
    bootstrap = read_table("m4_bootstrap").set_index("scope")
    assert bootstrap.loc["DOS_SYN_Hping", "valid_rounds"] == 0
    assert bootstrap.loc["NMAP_OS_DETECTION", "valid_rounds"] == 0
    assert bootstrap.loc["ARP_poisioning", "valid_rounds"] == 500
    bounds = read_table("m5_thresholds")
    assert bounds.min_m.tolist() == [12491, 18670, 9574, 14407]
    assert bounds.hit_at_previous.lt(bounds.q).all() and bounds.hit_at_min.ge(bounds.q).all()
    trials = read_table("m5_runs")
    assert len(trials) == 600 and not trials.duplicated(["method", "m", "seed"]).any()
    assert trials.loc[trials.method.eq("minimum"), "labels"].eq(12).all()
    assert len(read_table("m5_summary")) == 20


def verify_app():
    log = []

    @contextmanager
    def record(case, expected):
        row = {"case": case, "expected": expected, "actual": expected, "status": "PASS", "error": "", "retest": ""}
        try:
            yield
        except Exception as error:
            row.update(actual="Khác kỳ vọng", status="FAIL", error=str(error))
        log.append(row)

    app = AppTest.from_file(str(ROOT / "app/main.py"), default_timeout=25)

    def run():
        app.run()
        assert not app.exception, str(app.exception)

    def page(name):
        app.radio(key="route").set_value(name)
        run()

    with record("01 Bộ lọc và đặt lại", "D1 123.117, có tên 20.256 và 39,28%, đặt lại 123.117"):
        run()
        assert app.metric[0].value == "123.117"
        app.radio(key="filter_service").set_value("Có tên")
        run()
        assert app.metric[0].value == "20.256" and app.metric[1].value == "39,28%"
        app.button[0].click()
        run()
        assert app.metric[0].value == "123.117" and app.metric[1].value == "89,84%"
    with record("02 Rỗng, một nhãn và k", "Bộ lọc rỗng báo rõ. FIN có 28 dòng. k=500 báo lỗi. MQTT hạng 2 xuống 5. Nhãn mất có tổng 0 và hạng trống"):
        app.multiselect(key="filter_labels").set_value([])
        run()
        assert len(app.metric) == 0 and "Không có luồng" in app.info[0].value
        app.multiselect(key="filter_labels").set_value([RARE[0]])
        run()
        assert app.metric[0].value == "28"
        page("Thứ hạng và cực đại")
        app.selectbox(key="trim").set_value(500)
        run()
        assert "k nhỏ hơn" in app.warning[0].value
        app.button[0].click()
        run()
        app.selectbox(key="unit").set_value("payload")
        app.selectbox(key="trim").set_value(1)
        run()
        table = app.dataframe[0].value.set_index("Nhãn")
        assert table.loc["MQTT_Publish", ["Hạng gốc", "Hạng sau"]].tolist() == [2, 5]
        removed_label = "NMAP_XMAS_TREE_SCAN"
        app.multiselect(key="filter_labels").set_value([RARE[0], removed_label])
        app.multiselect(key="filter_protocol").set_value(["tcp"])
        app.radio(key="filter_service").set_value("Có tên")
        run()
        remaining = app.dataframe[0].value.set_index("Nhãn")
        assert remaining.loc[removed_label, ["Tổng sau", "Tỷ trọng sau (%)"]].tolist() == [0, 0]
        assert pd.isna(remaining.loc[removed_label, "Hạng sau"])
        app.button[0].click()
        run()
    with record("03 Cỡ mẫu và KPI", "KPI bất biến khi tăng 1.000 lên 10.000 điểm. Mẫu tối đa bằng 28 khi lọc một nhãn"):
        page("Lấy mẫu")
        before = [x.value for x in app.metric]
        app.selectbox(key="m").set_value(10000)
        run()
        assert [x.value for x in app.metric] == before
        assert app.dataframe[0].value["Điểm"].eq(10000).all()
        app.multiselect(key="filter_labels").set_value([RARE[0]])
        run()
        assert app.dataframe[0].value["Điểm"].eq(28).all() and "toàn bộ 28" in app.info[0].value
    with record("04 N, K và ngưỡng động", "N=28, K=28, ngưỡng 95% bằng 1. Nhãn SSH vắng do bộ lọc"):
        rare = app.dataframe[1].value.set_index("Nhãn hiếm")
        expected = threshold(28, 28, .95)
        assert rare.loc[RARE[0], ["N", "K", "m tối thiểu 95%"]].tolist() == [28, 28, expected]
        assert rare.loc[RARE[1], "P₀ ngẫu nhiên đơn"] == "Không còn trong tập"
        app.button[0].click()
        run()
    with record("05 Đối chiếu CSV trên bốn trang", "B1 số luồng, M1 payload, M4 ρ và M5 ngưỡng FIN khớp CSV. M2 và M4 ghi đúng phạm vi sau lọc"):
        page("Tổng quan")
        b1 = read_table("b1_labels").set_index(LABEL)
        assert app.dataframe[0].value.set_index(LABEL).loc["DOS_SYN_Hping", "flows"] == b1.loc["DOS_SYN_Hping", "flows"]
        page("Thứ hạng và cực đại")
        app.selectbox(key="unit").set_value("payload")
        run()
        assert app.dataframe[0].value.iloc[0]["Nhãn"] == read_table("m1_share").sort_values("payload", ascending=False).iloc[0][LABEL]
        page("Dịch vụ và tương quan")
        condition = "scope == 'ARP_poisioning' and a == 'flow_duration' and b == 'flow_pkts_payload.tot'"
        assert np.isclose(app.dataframe[1].value.query(condition).coefficient.iloc[0], read_table("m4_corr").query(condition).coefficient.iloc[0])
        app.radio(key="corr").set_value("pearson")
        run()
        assert np.isclose(app.dataframe[1].value.query(condition).coefficient.iloc[0], read_table("m4_pearson").query(condition).coefficient.iloc[0])
        app.multiselect(key="filter_labels").set_value(["ARP_poisioning"])
        app.multiselect(key="filter_protocol").set_value(["icmp"])
        run()
        assert app.metric[0].value == "8"
        comparison = json.loads(app.get("plotly_chart")[0].proto.spec)["data"]
        assert comparison[0]["name"] == "Theo nhãn và giao thức"
        scopes = app.dataframe[1].value
        assert set(scopes.scope) == {"Tập đang xét", "ARP_poisioning"}
        assert scopes.loc[scopes.scope.eq("Tập đang xét"), "n"].eq(8).all()
        assert any("không xác định" in caption.value for caption in app.caption)
        app.button[0].click()
        run()
        page("Lấy mẫu")
        np.testing.assert_equal(app.dataframe[1].value["m tối thiểu 95%"].to_numpy(),
                                read_table("m5_thresholds").query("q == .95").min_m.to_numpy())
        app.radio(key="variant").set_value("A · Cơ bản")
        run()
    results = write_table(pd.DataFrame(log), "test_log")
    print(results[["case", "status", "error"]].to_string(index=False))
    assert results.status.eq("PASS").all()


if __name__ == "__main__":
    verify_results()
    verify_app()
