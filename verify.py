"""Đối chiếu kết quả thực nghiệm, kiểm thử hồi quy và dashboard."""

from contextlib import contextmanager
from csv import writer
from io import StringIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from src import preprocessing as prep, quality
from src.preprocessing import KS, LABEL, PAYLOAD, RARE, ROOT, read_d1, read_table, write_table
from src.quality import validity
from src.sampling import threshold
from src.schema import RAW_COLUMNS


@contextmanager
def record_case(log, case, expected):
    observed = {}
    status, message = "PASS", ""
    try:
        yield observed
        if not observed:
            raise AssertionError("Ca kiểm thử chưa ghi giá trị quan sát.")
    except Exception as error:
        status = "FAIL"
        message = f"{type(error).__name__}: {error}"
    log.append({
        "case": case, "expected": expected,
        "actual": json.dumps(observed, ensure_ascii=False, default=str),
        "status": status, "error": message, "retest": "",
    })


def write_fixture_zip(path, header, values):
    csv = StringIO(newline="")
    lines = writer(csv)
    lines.writerow(header)
    lines.writerow(values)
    with ZipFile(path, "w") as archive:
        archive.writestr("RT_IOT2022", csv.getvalue())


def verify_core_regressions(log):
    stage = (ROOT / ".verification").resolve()
    if not stage.is_relative_to(ROOT.resolve()):
        raise ValueError("Thư mục kiểm thử phải nằm trong thư mục đồ án.")
    stage.mkdir(exist_ok=True)
    with TemporaryDirectory(prefix="verify-", dir=stage) as temporary:
        scratch = Path(temporary)
        archive = scratch / "fixture.zip"
        parquet = scratch / "flows.parquet"
        parquet.write_bytes(b"previous parquet")
        with patch.multiple(prep, RAW=archive, RESULTS=scratch), patch.object(quality, "PARQUET", parquet):
            with record_case(log, "S01 Lược đồ đầu vào",
                             "85 cột chuẩn. Cột thiếu, dư, trùng báo lỗi trước khi thay Parquet.") as seen:
                header = ["", *RAW_COLUMNS[1:]]
                row = list(range(85))
                write_fixture_zip(archive, list(reversed(header)), list(reversed(row)))
                loaded = prep.read_raw()
                seen.update(columns=len(loaded.columns) - 1, ordered=loaded.columns.tolist() == ["row_id", *RAW_COLUMNS])
                assert seen["columns"] == 85 and seen["ordered"]
                assert loaded.iloc[0, 1:].tolist() == row
                for column, replacement, expected in [
                    ("flow_FIN_flag_count", "typo", {("missing", "flow_FIN_flag_count"), ("extra", "typo")}),
                    ("id.orig_p", " id.resp_p ", {("missing", "id.orig_p"), ("duplicate", "id.resp_p")}),
                ]:
                    bad = [replacement if name == column else name for name in header]
                    write_fixture_zip(archive, bad, row)
                    try:
                        quality.preprocessing()
                    except ValueError as error:
                        assert "schema_errors.csv" in str(error)
                    else:
                        raise AssertionError(f"Tiêu đề sai được chấp nhận: {replacement}")
                    report = read_table("schema_errors")
                    found = set(zip(report.issue, report.column))
                    seen[column] = sorted(found)
                    assert found == expected
                    assert parquet.read_bytes() == b"previous parquet", "Parquet đã bị ghi đè khi tiêu đề sai."

            with record_case(log, "S02 Đối chiếu D0 và D1",
                             "Tổng độc lập khớp. D1 có số gói sai phải bị từ chối.") as seen:
                raw = pd.DataFrame({
                    LABEL: ["MQTT_Publish", "ARP_poisioning"], "service": [" mqtt ", "-"],
                    "fwd_pkts_tot": [3, 1], "bwd_pkts_tot": [1, 0], PAYLOAD: [20, 8],
                })
                d1 = prep.make_d1(raw.assign(service=raw.service.str.strip()))
                seen["totals"] = quality.reconcile_d0_d1(raw, d1)
                assert seen["totals"] == {"flows": 2, "labels": 2, "attacks": 1,
                                          "known": 1, "packets": 5, "payload": 28}
                bad = d1.copy()
                bad.loc[0, "packets"] += 1
                try:
                    quality.reconcile_d0_d1(raw, bad)
                except ValueError as error:
                    seen["mismatch"] = str(error)
                    assert "packets" in seen["mismatch"]
                else:
                    raise AssertionError("Số gói sai vẫn qua đối chiếu.")

    with record_case(log, "S03 Sai lệch tốc độ",
                     "Tính lại hai tốc độ. Thời lượng 0 và mẫu số sai số bằng 0 để trống.") as seen:
        data = pd.DataFrame({
            "row_id": [0, 1, 2], LABEL: ["Thing_Speak"] * 3, "flow_duration": [2., 0., .5],
            "fwd_pkts_tot": [3, 1, 1], "bwd_pkts_tot": [1, 0, 2], PAYLOAD: [20, 0, 4],
            "payload_bytes_per_second": [10, 100, 0], "flow_pkts_per_sec": [2, 100, 5],
        })
        before = data.copy(deep=True)
        checked = quality.rate_measurements(data)
        zero = checked.loc[checked.row_id.eq(1)]
        summary = quality.summarize_rates(checked, "speed").set_index("speed")
        seen.update(
            rates=summary.index.tolist(),
            close_rows=summary.close_rows.astype(int).tolist(),
            blank_zero_duration=int(zero.calculated.isna().sum()),
            relative_error_when_original_is_zero=int(checked.loc[checked.original.eq(0), "relative_error"].notna().sum()),
        )
        pd.testing.assert_frame_equal(data, before)
        assert seen["close_rows"] == [1, 1]
        assert seen["blank_zero_duration"] == 2 and zero.close.isna().all()
        assert seen["relative_error_when_original_is_zero"] == 0

    with record_case(log, "S04 Các nhãn dẫn đầu M3",
                     "Có DOS_SYN_Hping hạng 1 ở k=500, MQTT hạng 2 xuống 5 và giữ đồng hạng.") as seen:
        from matplotlib import pyplot as plt
        from src.visuals import m3_rank_figure

        scenarios = read_table("m3_scenarios")
        fig = m3_rank_figure(scenarios)
        try:
            axis = fig.get_axes()[0]
            ranks = {line.get_label(): line.get_ydata().tolist() for line in axis.lines}
            seen.update(leaders=sorted(ranks), dos_k500=ranks["DOS_SYN_Hping"][KS.index(500)],
                        mqtt_k0_k1=ranks["MQTT_Publish"][:2])
            assert set(ranks) == set(scenarios.loc[scenarios["rank"].le(3), LABEL])
            assert seen["dos_k500"] == 1 and seen["mqtt_k0_k1"] == [2, 5]
            assert axis.yaxis_inverted() and np.equal(np.mod(axis.get_yticks(), 1), 0).all()
        finally:
            plt.close(fig)
        tied = pd.DataFrame({"k": [0, 0], LABEL: ["Thing_Speak", "Wipro_bulb"], "rank": [3, 3]})
        fig = m3_rank_figure(tied)
        try:
            plotted = {line.get_label(): line.get_ydata() for line in fig.get_axes()[0].lines}
            seen["tied_leaders"] = sorted(plotted)
            assert set(plotted) == set(tied[LABEL])
            assert all(np.isnan(values[1:]).all() for values in plotted.values())
        finally:
            plt.close(fig)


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
    assert versions.loc[["D0", "D1"], "columns"].tolist() == [85, 89]
    assert read_table("schema_errors").empty
    comparison = read_table("d0_d1_check")
    assert comparison["match"].all() and comparison.D0.eq(comparison.D1).all()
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
    return {"flows": len(flows), "D0": versions.loc["D0", "columns"], "D1": versions.loc["D1", "columns"],
            "duplicates": int(input_summary["exact_duplicate_rows"]), "trials": len(trials)}


def verify_extended_results(log):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from PIL import Image
    import tracemalloc
    from src import sampling

    with record_case(log, "S03 Bảng tốc độ thực tế",
                     "Hai tốc độ, 107.136 dòng dương, 15.981 dòng bằng 0, 21.183 dòng payload khớp.") as seen:
        rates = read_table("rate_check").set_index("speed")
        grouped = read_table("rate_by_label").groupby("speed")[["comparable_rows", "close_rows"]].sum()
        seen["rates"] = rates[["comparable_rows", "undefined_duration_zero", "close_rows"]].to_dict("index")
        assert set(rates.index) == {"payload_bytes_per_second", "flow_pkts_per_sec"}
        assert rates.comparable_rows.eq(107136).all() and rates.undefined_duration_zero.eq(15981).all()
        assert rates.loc["payload_bytes_per_second", "close_rows"] == 21183
        assert rates.rtol.eq(1e-5).all() and rates.atol.eq(1e-6).all()
        pd.testing.assert_frame_equal(grouped, rates[["comparable_rows", "close_rows"]].sort_index(), check_dtype=False)

    with record_case(log, "S05 Thời gian dựng và kết xuất",
                     "600 lượt duy nhất có figure_ms, render_ms hữu hạn. 20 dòng tổng hợp có Q1, trung vị, Q3.") as seen:
        runs, summary = read_table("m5_runs"), read_table("m5_summary")
        seen.update(runs=len(runs), unique_runs=len(runs.drop_duplicates(["method", "m", "seed"])),
                    summary_rows=len(summary), finite_rows=int(np.isfinite(runs[["figure_ms", "render_ms"]]).all(axis=1).sum()))
        assert seen == {"runs": 600, "unique_runs": 600, "summary_rows": 20, "finite_rows": 600}
        assert runs[["figure_ms", "render_ms"]].ge(0).all().all()
        for metric in ("figure_ms", "render_ms"):
            q1, middle, q3 = (summary[f"{metric}_{name}"] for name in ("q1", "median", "q3"))
            assert np.isfinite([q1, middle, q3]).all() and q1.le(middle).all() and middle.le(q3).all()

    with record_case(log, "S06 Phạm vi bộ nhớ",
                     "Theo dõi cấp phát từ tạo nhóm qua kết xuất. Dừng tracemalloc khi hoàn tất hoặc gặp lỗi.") as seen:
        sample = pd.DataFrame({LABEL: ["Thing_Speak", "MQTT_Publish"], "flow_duration": [0., 1.], PAYLOAD: [0, 4]})
        original_strata, original_draw = sampling.strata, FigureCanvasAgg.draw

        def observed_strata(labels):
            seen["strata_traced"] = tracemalloc.is_tracing()
            return original_strata(labels)

        def observed_draw(canvas):
            seen["draw_traced"] = tracemalloc.is_tracing()
            return original_draw(canvas)

        with patch.object(sampling, "strata", observed_strata), patch.object(FigureCanvasAgg, "draw", observed_draw):
            peak = sampling.python_peak_mib(sample, sample[LABEL].to_numpy(), "minimum", 2, 42)
        assert seen["strata_traced"] and seen["draw_traced"] and np.isfinite(peak) and peak > 0
        with patch.object(sampling, "drawing", side_effect=RuntimeError("Lỗi thử khi dựng hình")):
            try:
                sampling.python_peak_mib(sample, sample[LABEL].to_numpy(), "minimum", 2, 42)
            except RuntimeError as error:
                seen["fixture_error"] = str(error)
        seen["stopped_after_error"] = not tracemalloc.is_tracing()
        assert seen["stopped_after_error"] and "fixture_error" in seen
        measured = read_table("m5_runs").python_peak_mib
        seen["valid_mib_rows"] = int((np.isfinite(measured) & measured.ge(0)).sum())
        assert seen["valid_mib_rows"] == 600

    with record_case(log, "S08 Từ điển biến",
                     "84 tên duy nhất, có nhóm và phân biệt IAT trung bình với độ lệch chuẩn.") as seen:
        dictionary = read_table("dictionary").set_index("field")
        seen.update(fields=len(dictionary), unique=dictionary.index.nunique(),
                    iat=dictionary.loc[["flow_iat.avg", "flow_iat.std"], "description"].tolist(),
                    grouped=int(read_table("dictionary_groups").fields.sum()))
        assert seen["fields"] == seen["unique"] == seen["grouped"] == 84
        assert "Trung bình" in seen["iat"][0] and "Độ lệch chuẩn" in seen["iat"][1]
        assert dictionary.group.notna().all()

    with record_case(log, "S09 Nhật ký ca cố ý sai",
                     "Ca cố ý sai phải ghi FAIL, giá trị quan sát khác kỳ vọng và nguyên nhân.") as seen:
        fixture_log = []
        with record_case(fixture_log, "Chuỗi thử", "Giá trị bằng 12") as observed:
            observed["value"] = 11
            assert observed["value"] == 12, "Dữ liệu thử cố ý sai"
        row = fixture_log[0]
        seen.update(status=row["status"], observed=json.loads(row["actual"]), error=row["error"])
        assert seen["status"] == "FAIL" and seen["observed"] == {"value": 11}
        assert "Dữ liệu thử cố ý sai" in seen["error"]

    with record_case(log, "A01–A07 Bảng phân tích",
                     "Thống kê, trùng, thời lượng, tỷ trọng B5, hexbin và Pareto khớp D1.") as seen:
        stats = read_table("descriptive_stats").set_index("field")
        assert not {"row_id", "source_index", "id.orig_p", "id.resp_p"}.intersection(stats.index)
        np.testing.assert_allclose(stats.iqr, stats.q3 - stats.q1)
        np.testing.assert_allclose(stats.var_sample, stats.std_sample ** 2, rtol=1e-8)
        duplicates = read_table("duplicates_by_label")
        zero = read_table("zero_duration").set_index(LABEL)
        services = read_table("b5_service")
        ports = read_table("b7_ports")
        seen.update(duplicate_rows=int(duplicates.duplicate_rows.sum()), zero_rows=int(zero.zero_rows.sum()),
                    fin_zero=int(zero.loc[RARE[0], "zero_rows"]), durations=len(read_table("b4_duration")),
                    service_rows=int(services.flows.sum()), hexbin_rows=int(read_table("b6_hexbin").flows.sum()),
                    final_port_pct=ports.cumulative_pct.iloc[-1])
        assert seen == {"duplicate_rows": 5195, "zero_rows": 15981, "fin_zero": 24, "durations": 12,
                        "service_rows": 123117, "hexbin_rows": 123117, "final_port_pct": 100}
        assert len(duplicates) == 12 and read_table("duplicates_by_protocol").duplicate_rows.sum() == 5195
        assert (zero.zero_rows + zero.positive_rows).eq(zero.rows).all()
        np.testing.assert_allclose(services.groupby(LABEL).pct.sum(), 100)
        assert ports.flows.sum() == 123117 and ports.flows.is_monotonic_decreasing

    with record_case(log, "A08 Độ nhạy tương quan",
                     "T0–T2 khớp mốc Spearman. T1/T2 cùng row_id. FIN còn bốn luồng.") as seen:
        corr, delta, members = (read_table(name) for name in ("m4_duration_corr", "m4_duration_delta", "m4_duration_rows"))
        pair = 'a == "flow_duration" and b == "flow_pkts_per_sec" and method == "spearman"'
        estimates = corr.query(pair + ' and scope == "D1"').set_index("scenario").loc[["T0", "T1", "T2"]]
        fin = corr.query(pair).loc[lambda rows: rows.scope.eq(RARE[0]) & rows.scenario.eq("T1")].iloc[0]
        seen.update(n=estimates.n.tolist(), spearman=estimates.coefficient.tolist(), same_row_ids=len(members), fin_n=int(fin.n))
        np.testing.assert_allclose(seen["spearman"], [-.29593, -.98761, -.99986], atol=1e-5, rtol=0)
        assert seen["n"] == [123117, 107136, 107136] and seen["same_row_ids"] == 107136
        assert members.row_id_T1.is_unique and members.row_id_T1.equals(members.row_id_T2)
        assert fin.n == 4 and fin.small_group
        assert corr.groupby(["scenario", "method", "scope"]).size().eq(15).all()
        np.testing.assert_allclose(delta.delta_filter, delta.T1 - delta.T0)
        np.testing.assert_allclose(delta.delta_recalculated, delta.T2 - delta.T1)

    with record_case(log, "Biểu đồ PNG 900 DPI",
                     "31 biểu đồ PNG có mật độ 900 DPI và chú thích nguồn, phạm vi, cỡ tập.") as seen:
        names = [
            "diagnostic_hist", "diagnostic_box", "b1_labels", "b2_proto", "b3_packets",
            "m1_rank", "m2_rates", "m2_retention", "m3_ranks", "m3_share", "m3_lorenz",
            "m4_heatmap", "m4_bootstrap", "m5_probability", "m5_coverage", "m5_tradeoff",
            "quality_counts", "duplicate_rates", "outlier_rules", "zero_duration",
            "b4_violin", "b5_services", "b6_density", "b7_pareto", "m1_d2_delta",
            "m4_overall", "m4_methods", "m4_duration", "m5_time", "m5_memory", "m5_render",
        ]
        seen["png"] = []
        for name in names:
            with Image.open(ROOT / "figures" / f"{name}.png") as image:
                assert image.width > 0 and image.height > 0 and image.format == "PNG"
                dpi = image.info.get("dpi", (0, 0))
                assert all(abs(value - 900) < .05 for value in dpi), (name, dpi)
                caption = image.info.get("Description", "")
                assert caption.startswith("Nguồn RT-IoT2022 (UCI).") and "N = " in caption, name
                image.verify()
            seen["png"].append(name)
        seen["count"] = len(seen["png"])


def run_app(app):
    app.run()
    assert not app.exception, str(app.exception)
    return app


def open_dashboard():
    return run_app(AppTest.from_file(str(ROOT / "app/main.py"), default_timeout=40))


def open_page(app, name):
    app.radio(key="route").set_value(name)
    run_app(app)


def verify_app(log):
    with record_case(log, "01 Bộ lọc và đặt lại", "D1 123.117, có tên 20.256 và 39,28%, đặt lại 123.117") as seen:
        app = open_dashboard()
        seen["initial"] = app.metric[0].value
        app.radio(key="filter_service").set_value("Có tên")
        run_app(app)
        seen["named"] = [app.metric[0].value, app.metric[1].value]
        app.button[0].click()
        run_app(app)
        seen["reset"] = [app.metric[0].value, app.metric[1].value]
        assert seen == {"initial": "123.117", "named": ["20.256", "39,28%"], "reset": ["123.117", "89,84%"]}

    with record_case(log, "02 Rỗng, một nhãn và k",
                     "Rỗng báo rõ. FIN có 28 luồng. k=500 báo lỗi. MQTT hạng 2 xuống 5. Nhãn mất có tổng 0 và hạng trống.") as seen:
        app = open_dashboard()
        app.multiselect(key="filter_labels").set_value([])
        run_app(app)
        seen["empty"] = app.info[0].value
        assert len(app.metric) == 0 and "Không có luồng" in seen["empty"]
        app.multiselect(key="filter_labels").set_value([RARE[0]])
        run_app(app)
        seen["fin_flows"] = app.metric[0].value
        assert seen["fin_flows"] == "28"
        open_page(app, "Thứ hạng và cực đại")
        app.selectbox(key="trim").set_value(500)
        run_app(app)
        seen["invalid_k"] = app.warning[0].value
        assert "k nhỏ hơn" in seen["invalid_k"]
        app.button[0].click()
        run_app(app)
        app.selectbox(key="unit").set_value("payload")
        app.selectbox(key="trim").set_value(1)
        run_app(app)
        table = app.dataframe[0].value.set_index("Nhãn")
        seen["mqtt_ranks"] = table.loc["MQTT_Publish", ["Hạng gốc", "Hạng sau"]].tolist()
        assert seen["mqtt_ranks"] == [2, 5]
        removed_label = "NMAP_XMAS_TREE_SCAN"
        app.multiselect(key="filter_labels").set_value([RARE[0], removed_label])
        app.multiselect(key="filter_protocol").set_value(["tcp"])
        app.radio(key="filter_service").set_value("Có tên")
        run_app(app)
        remaining = app.dataframe[0].value.set_index("Nhãn")
        seen["missing_total_and_pct"] = remaining.loc[removed_label, ["Tổng sau", "Tỷ trọng sau (%)"]].tolist()
        seen["missing_rank"] = bool(pd.isna(remaining.loc[removed_label, "Hạng sau"]))
        assert seen["missing_total_and_pct"] == [0, 0] and seen["missing_rank"]

    with record_case(log, "03 Cỡ mẫu và KPI",
                     "KPI giữ nguyên từ 1.000 lên 10.000 điểm. FIN giới hạn mẫu còn 28.") as seen:
        app = open_dashboard()
        open_page(app, "Lấy mẫu")
        seen["before_kpi"] = [metric.value for metric in app.metric]
        app.selectbox(key="m").set_value(10000)
        run_app(app)
        seen["after_kpi"] = [metric.value for metric in app.metric]
        seen["large_samples"] = app.dataframe[0].value["Điểm"].tolist()
        assert seen["after_kpi"] == seen["before_kpi"] and seen["large_samples"] == [10000] * 4
        app.multiselect(key="filter_labels").set_value([RARE[0]])
        run_app(app)
        seen["fin_samples"] = app.dataframe[0].value["Điểm"].tolist()
        assert seen["fin_samples"] == [28] * 4 and "toàn bộ 28" in app.info[0].value

    with record_case(log, "04 N, K và ngưỡng động",
                     "FIN có N=K=28, ngưỡng 95% bằng 1. SSH vắng sau lọc.") as seen:
        app = open_dashboard()
        app.multiselect(key="filter_labels").set_value([RARE[0]])
        open_page(app, "Lấy mẫu")
        rare = app.dataframe[1].value.set_index("Nhãn hiếm")
        seen["fin_n_k_threshold"] = rare.loc[RARE[0], ["N", "K", "m tối thiểu 95%"]].tolist()
        seen["ssh"] = rare.loc[RARE[1], "P₀ ngẫu nhiên đơn"]
        assert seen["fin_n_k_threshold"] == [28, 28, threshold(28, 28, .95)]
        assert seen["ssh"] == "Không còn trong tập"

    with record_case(log, "05 Đối chiếu CSV trên bốn trang phân tích",
                     "B1, M1, M4 và M5 khớp CSV. M2/M4 đúng phạm vi sau lọc.") as seen:
        app = open_dashboard()
        b1 = read_table("b1_labels").set_index(LABEL)
        seen["dos_flows"] = int(app.dataframe[0].value.set_index(LABEL).loc["DOS_SYN_Hping", "flows"])
        assert seen["dos_flows"] == b1.loc["DOS_SYN_Hping", "flows"]
        open_page(app, "Thứ hạng và cực đại")
        app.selectbox(key="unit").set_value("payload")
        run_app(app)
        seen["payload_leader"] = app.dataframe[0].value.iloc[0]["Nhãn"]
        assert seen["payload_leader"] == read_table("m1_share").sort_values("payload", ascending=False).iloc[0][LABEL]
        open_page(app, "Dịch vụ và tương quan")
        condition = "scope == 'ARP_poisioning' and a == 'flow_duration' and b == 'flow_pkts_payload.tot'"
        for method, csv in [("spearman", "m4_corr"), ("pearson", "m4_pearson")]:
            app.radio(key="corr").set_value(method)
            run_app(app)
            seen[method] = app.dataframe[1].value.query(condition).coefficient.iloc[0]
            assert np.isclose(seen[method], read_table(csv).query(condition).coefficient.iloc[0])
        app.multiselect(key="filter_labels").set_value(["ARP_poisioning"])
        app.multiselect(key="filter_protocol").set_value(["icmp"])
        run_app(app)
        comparison = json.loads(app.get("plotly_chart")[0].proto.spec)["data"]
        seen["m2_filtered_scope"] = comparison[0]["name"]
        assert app.metric[0].value == "8" and seen["m2_filtered_scope"] == "Theo nhãn và giao thức"
        scopes = app.dataframe[1].value
        seen["m4_filtered_n"] = scopes.loc[scopes.scope.eq("Tập đang xét"), "n"].unique().tolist()
        assert set(scopes.scope) == {"Tập đang xét", "ARP_poisioning"}
        assert seen["m4_filtered_n"] == [8]
        assert any("không xác định" in caption.value for caption in app.caption)
        app.button[0].click()
        run_app(app)
        open_page(app, "Lấy mẫu")
        seen["thresholds_95"] = app.dataframe[1].value["m tối thiểu 95%"].tolist()
        assert seen["thresholds_95"] == read_table("m5_thresholds").query("q == .95").min_m.tolist()

    with record_case(log, "S07 Phạm vi M2/M4 trên bản A và B",
                     "Có tên: M2 lấy 123.117 luồng trước lọc dịch vụ, M4 và KPI lấy 20.256 luồng.") as seen:
        app = open_dashboard()
        app.radio(key="filter_service").set_value("Có tên")
        open_page(app, "Dịch vụ và tương quan")
        for variant in ("A · Cơ bản", "B · Có chú thích"):
            app.radio(key="variant").set_value(variant)
            run_app(app)
            m2 = next(caption.value for caption in app.caption if caption.value.startswith("M2 áp"))
            m4 = next(caption.value for caption in app.caption if caption.value.startswith("M4 áp"))
            counts = app.dataframe[1].value.query('scope == "Tập đang xét"').n.unique().tolist()
            seen[variant] = {"m2": m2, "m4": m4, "kpi": app.metric[0].value, "n": counts}
            assert "123.117" in m2 and "20.256" in m4 and counts == [20256]
            assert seen[variant]["kpi"] == "20.256"

    with record_case(log, "D01 và D05 Trang chất lượng và đặt lại trên 5 trang",
                     "Cả năm trang khớp đường dẫn, lọc được Có tên và khôi phục D1. Bảng chất lượng dùng đúng mẫu số.") as seen:
        app = open_dashboard()
        pages = {
            "Tổng quan": "Cơ cấu lưu lượng", "Thứ hạng và cực đại": "Thứ hạng theo đơn vị và luồng cực đại",
            "Dịch vụ và tương quan": "Dịch vụ và tương quan", "Lấy mẫu": "Khả năng quan sát nhãn hiếm",
            "Chất lượng dữ liệu": "Chất lượng dữ liệu",
        }
        assert app.radio(key="route").options == list(pages)
        for name, heading in pages.items():
            open_page(app, name)
            assert any(header.value == heading for header in app.header)
            app.radio(key="filter_service").set_value("Có tên")
            run_app(app)
            named = app.metric[0].value
            app.button[0].click()
            run_app(app)
            seen[name] = [named, app.metric[0].value]
            assert seen[name] == ["20.256", "123.117"]
        assert app.dataframe[0].value["Số luồng"].tolist() == [123117, 123117]
        app.multiselect(key="filter_labels").set_value([RARE[0]])
        run_app(app)
        stats = app.dataframe[1].value.set_index("Chỉ tiêu")
        seen["zero_fin"] = int(stats.loc["Thời lượng bằng 0", "Số luồng"])
        assert seen["zero_fin"] == 24 and np.isclose(stats.loc["Thời lượng bằng 0", "Tỷ lệ (%)"], 2400 / 28)
        app.multiselect(key="filter_labels").set_value([])
        run_app(app)
        assert any("Không có luồng" in info.value for info in app.info)

    with record_case(log, "D02–D03 D2, Lorenz và Gini",
                     "D2 có 117.922 luồng. Gini k=0 và k=1 khớp. Payload 0 ẩn Gini.") as seen:
        app = open_dashboard()
        open_page(app, "Thứ hạng và cực đại")
        metrics = {metric.label: metric.value for metric in app.metric}
        seen["d2"] = metrics["D2 sau lọc"]
        assert seen["d2"] == "117.922"
        app.selectbox(key="trim").set_value(1)
        run_app(app)
        metrics = {metric.label: metric.value for metric in app.metric}
        seen["gini"] = [metrics["Gini · D1 đang xét"], metrics["Gini · Sau khi bỏ 1"]]
        assert seen["gini"] == ["0,8519", "0,8257"]
        assert len(app.get("plotly_chart")) == 2
        available = read_d1([LABEL, "proto", "service_known", PAYLOAD])
        zero = available.groupby([LABEL, "proto", "service_known"])[PAYLOAD].sum().loc[lambda totals: totals.eq(0)]
        label, protocol, known = zero.index[0]
        app.button[0].click()
        run_app(app)
        app.multiselect(key="filter_labels").set_value([label])
        app.multiselect(key="filter_protocol").set_value([protocol])
        app.radio(key="filter_service").set_value("Có tên" if known else "Chưa xác định")
        run_app(app)
        seen["zero_payload_messages"] = [info.value for info in app.info if "Gini không xác định" in info.value]
        assert len(seen["zero_payload_messages"]) == 2
        assert not any(metric.label.startswith("Gini") for metric in app.metric)

    with record_case(log, "D04 M4.1 và biểu đồ hiệu năng",
                     "FIN còn bốn luồng trong T2. Đặt lại về T0. Có ba hình hiệu năng và nhắc chạy notebook khi thiếu CSV.") as seen:
        app = open_dashboard()
        app.multiselect(key="filter_labels").set_value([RARE[0]])
        open_page(app, "Dịch vụ và tương quan")
        app.selectbox(key="corr_scenario").set_value("T2")
        run_app(app)
        seen["fin_t2"] = app.dataframe[1].value.n.unique().tolist()
        assert seen["fin_t2"] == [4]
        app.button[0].click()
        run_app(app)
        seen["reset_scenario"] = app.selectbox(key="corr_scenario").value
        assert seen["reset_scenario"] == "T0"
        open_page(app, "Lấy mẫu")
        seen["performance_figures"] = len(app.get("plotly_chart")) - 1
        assert seen["performance_figures"] == 3
        with TemporaryDirectory(prefix="missing-summary-", dir=ROOT / ".verification") as empty:
            with patch.object(prep, "RESULTS", Path(empty)):
                fallback = open_dashboard()
                open_page(fallback, "Lấy mẫu")
                seen["missing_summary"] = [info.value for info in fallback.info]
                assert any("Chạy notebook 07" in message for message in seen["missing_summary"])


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    log = []
    with record_case(log, "00 Mốc dữ liệu và kết quả hiện có", "Đúng dữ liệu RT-IoT2022 và các phép thử B1–B3, M1–M5.") as observed:
        observed.update(verify_results())
    verify_core_regressions(log)
    verify_extended_results(log)
    verify_app(log)
    results = write_table(pd.DataFrame(log), "test_log")
    print(results[["case", "status", "error"]].to_string(index=False))
    if not results.status.eq("PASS").all():
        raise SystemExit("Có ca kiểm thử thất bại. Xem results/test_log.csv.")
