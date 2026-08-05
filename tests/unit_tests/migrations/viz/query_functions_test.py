# Licensed to the Apache Software Foundation (ASF) under one
# or more contributor license agreements.  See the NOTICE file
# distributed with this work for additional information
# regarding copyright ownership.  The ASF licenses this file
# to you under the Apache License, Version 2.0 (the
# "License"); you may not use this file except in compliance
# with the License.  You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing,
# software distributed under the License is distributed on an
# "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
# KIND, either express or implied.  See the License for the
# specific language governing permissions and limitations
# under the License.

from __future__ import annotations

import math
from typing import Any

import pytest

from superset.migrations.shared.migrate_viz.query_functions import (
    build_query_context,
    build_query_object,
    contribution_operator,
    convert_filter,
    DatasourceKey,
    DatasourceType,
    drop_none_values,
    ensure_is_array,
    ensure_is_int,
    extract_extra_metrics,
    extract_extras,
    extract_fields_from_form_data,
    extract_query_fields,
    flatten_operator,
    get_column_label,
    get_metric_label,
    get_metric_offsets_map,
    get_x_axis_column,
    get_x_axis_label,
    histogram_operator,
    is_adhoc_column,
    is_adhoc_metric_simple,
    is_adhoc_metric_sql,
    is_binary_operator,
    is_defined,
    is_empty,
    is_physical_column,
    is_query_form_column,
    is_query_form_metric,
    is_saved_metric,
    is_set_operator,
    is_simple_adhoc_filter,
    is_time_comparison,
    is_unary_operator,
    is_x_axis_set,
    normalize_order_by,
    normalize_time_column,
    omit,
    pivot_operator,
    process_filters,
    prophet_operator,
    rank_operator,
    remove_duplicates,
    remove_form_data_suffix,
    rename_operator,
    resample_operator,
    retain_form_data_suffix,
    rolling_window_operator,
    sanitize_clause,
    sort_operator,
    time_compare_operator,
    time_compare_pivot_operator,
)

ADHOC_COLUMN = {
    "sqlExpression": "ds",
    "label": "Date",
    "expressionType": "SQL",
}

SIMPLE_METRIC = {
    "expressionType": "SIMPLE",
    "aggregate": "SUM",
    "column": {"columnName": "num"},
}

SQL_METRIC = {"expressionType": "SQL", "sqlExpression": "COUNT(*)"}


def test_datasource_key() -> None:
    table_key = DatasourceKey("42__table")
    query_key = DatasourceKey("7__query")

    assert table_key.id == 42
    assert table_key.type == DatasourceType.Table
    assert str(table_key) == "42__table"
    assert query_key.to_object() == {"id": 7, "type": "query"}


def test_ensure_is_array() -> None:
    assert ensure_is_array() == []
    assert ensure_is_array(None) == []
    assert ensure_is_array("a") == ["a"]
    assert ensure_is_array(["a"]) == ["a"]


def test_is_empty() -> None:
    assert is_empty(None) is True
    assert is_empty([]) is True
    assert is_empty({}) is True
    assert is_empty("") is True
    assert is_empty(["a"]) is False
    assert is_empty(0) is False


def test_metric_type_predicates() -> None:
    assert is_saved_metric("count") is True
    assert is_adhoc_metric_simple(SIMPLE_METRIC) is True
    assert is_adhoc_metric_simple(SQL_METRIC) is False
    assert is_adhoc_metric_sql(SQL_METRIC) is True
    assert is_adhoc_metric_sql("count") is False
    assert is_query_form_metric("count") is True
    assert is_query_form_metric({"expressionType": "OTHER"}) is False


def test_get_metric_label() -> None:
    assert get_metric_label("count") == "count"
    assert get_metric_label({"label": "Total"}) == "Total"
    assert get_metric_label(SIMPLE_METRIC) == "SUM(num)"
    assert (
        get_metric_label(
            {
                "expressionType": "SIMPLE",
                "aggregate": "SUM",
                "column": {"column_name": "num"},
            }
        )
        == "SUM(num)"
    )
    assert get_metric_label(SQL_METRIC) == "COUNT(*)"


def test_extract_extra_metrics() -> None:
    form_data = {
        "timeseries_limit_metric": "count",
        "x_axis_sort": "count",
        "metrics": ["sum__num"],
    }

    assert extract_extra_metrics(form_data) == ["count"]
    assert extract_extra_metrics({**form_data, "groupby": ["gender"]}) == []
    assert extract_extra_metrics({**form_data, "metrics": ["count"]}) == []
    assert extract_extra_metrics({"x_axis_sort": "count"}) == []


def test_get_metric_offsets_map() -> None:
    query_object: dict[str, Any] = {"metrics": ["count", SIMPLE_METRIC]}

    assert get_metric_offsets_map({"time_compare": ["1 year ago"]}, query_object) == {
        "count__1 year ago": "count",
        "SUM(num)__1 year ago": "SUM(num)",
    }
    assert get_metric_offsets_map({}, {}) == {}


def test_is_time_comparison() -> None:
    query_object = {"metrics": ["count"]}

    assert (
        is_time_comparison(
            {"comparison_type": "values", "time_compare": ["1 year ago"]},
            query_object,
        )
        is True
    )
    assert (
        is_time_comparison({"comparison_type": "values"}, query_object) is False
    )  # no offsets
    assert (
        is_time_comparison({"time_compare": ["1 year ago"]}, query_object) is False
    )  # no comparison type


def test_ensure_is_int() -> None:
    assert ensure_is_int("5") == 5
    assert ensure_is_int(5) == 5
    assert ensure_is_int("abc", 3) == 3
    assert math.isnan(ensure_is_int(None))
    assert math.isnan(ensure_is_int(5.9))


def test_column_predicates() -> None:
    assert is_physical_column("ds") is True
    assert is_adhoc_column(ADHOC_COLUMN) is True
    assert is_adhoc_column("ds") is False
    assert is_adhoc_column({"sqlExpression": "ds"}) is False
    assert is_query_form_column(ADHOC_COLUMN) is True
    assert is_query_form_column(42) is False


def test_x_axis_helpers() -> None:
    assert is_x_axis_set({"x_axis": "ds"}) is True
    assert is_x_axis_set({}) is False
    assert get_x_axis_column({}) is None
    assert get_x_axis_column({"x_axis": "ds"}) == "ds"
    assert get_x_axis_column({"granularity_sqla": "ds"}) == "__timestamp"
    assert get_x_axis_label({"x_axis": ADHOC_COLUMN}) == "Date"
    assert get_x_axis_label({}) is None


def test_get_column_label() -> None:
    assert get_column_label("ds") == "ds"
    assert get_column_label(ADHOC_COLUMN) == "Date"
    assert get_column_label({"sqlExpression": "ds"}) == "ds"


def test_time_compare_pivot_operator() -> None:
    form_data = {
        "x_axis": "ds",
        "comparison_type": "values",
        "time_compare": ["1 year ago"],
    }
    query_object = {"metrics": ["count"], "columns": ["gender"]}

    assert time_compare_pivot_operator(form_data, query_object) == {
        "operation": "pivot",
        "options": {
            "index": ["ds"],
            "columns": ["gender"],
            "drop_missing_columns": True,
            "aggregates": {
                "count": {"operator": "mean"},
                "count__1 year ago": {"operator": "mean"},
            },
        },
    }
    assert time_compare_pivot_operator({"x_axis": "ds"}, query_object) is None


def test_pivot_operator() -> None:
    operator = pivot_operator(
        {"x_axis": "ds", "show_empty_columns": True},
        {"metrics": ["count"], "series_columns": ["gender"]},
    )

    assert operator == {
        "operation": "pivot",
        "options": {
            "index": ["ds"],
            "columns": ["gender"],
            "aggregates": {"count": {"operator": "mean"}},
            "drop_missing_columns": False,
        },
    }
    assert pivot_operator({"x_axis": "ds"}, {}) is None


def test_normalize_order_by() -> None:
    valid = {"orderby": [["count", True]]}
    assert normalize_order_by(valid) is valid

    assert normalize_order_by(
        {"orderby": [["count"]], "series_limit_metric": "count", "order_desc": True}
    ) == {"orderby": [["count", False]]}

    assert normalize_order_by({"legacy_order_by": "count"}) == {
        "orderby": [["count", True]]
    }

    assert normalize_order_by({"metrics": ["count"], "order_desc": True}) == {
        "metrics": ["count"],
        "orderby": [["count", False]],
    }

    assert normalize_order_by({"metrics": []}) == {"metrics": []}


def test_remove_duplicates() -> None:
    assert remove_duplicates(["a", "b", "a"]) == ["a", "b"]
    assert remove_duplicates(
        [{"label": "a"}, {"label": "a"}, {"label": "b"}],
        lambda item: item["label"],
    ) == [{"label": "a"}, {"label": "b"}]


def test_extract_fields_from_form_data() -> None:
    aliases = {"all_columns": "columns", "series": "groupby", "metric": "metrics"}

    assert extract_fields_from_form_data(
        {
            "metric": "count",
            "series": "gender",
            "orderby": ["ds"],
            "ignored": None,
        },
        aliases,
        "aggregate",
    ) == (["gender"], ["count"], ["ds"])

    assert extract_fields_from_form_data(
        {"all_columns": ["ds"], "metrics": ["count"]},
        aliases,
        "raw",
    ) == (["ds"], [], [])

    assert extract_fields_from_form_data(
        {"columns": ["ds"], "metric": "count"},
        aliases,
        "aggregate",
    ) == ([], ["count"], [])


def test_extract_query_fields() -> None:
    assert extract_query_fields(
        {
            "metric": "count",
            "groupby": ["gender", ""],
            "order_by_cols": ['["ds", true]'],
        }
    ) == {
        "columns": ["gender"],
        "orderby": [["ds", True]],
        "metrics": ["count"],
    }

    assert extract_query_fields({"query_mode": "raw", "all_columns": ["ds"]}) == {
        "columns": ["ds"],
        "orderby": None,
        "metrics": None,
    }


def test_extract_query_fields_with_invalid_orderby() -> None:
    with pytest.raises(ValueError, match="Found invalid orderby options"):
        extract_query_fields({"order_by_cols": ["not json"]})


def test_extract_extras() -> None:
    extract = extract_extras(
        {
            "extra_filters": [
                {"col": "__time_range", "val": "Last week"},
                {"col": "__time_col", "val": "ds"},
                {"col": "gender", "val": ["boy"], "op": "IN"},
            ],
            "time_grain_sqla": "P1D",
        }
    )

    assert extract == {
        "filters": [{"col": "gender", "val": ["boy"], "op": "IN"}],
        "extras": {"time_grain_sqla": "P1D"},
        "applied_time_extras": {"__time_range": "Last week", "__time_col": "ds"},
        "time_range": "Last week",
        "granularity": "ds",
    }


def test_extract_extras_without_granularity() -> None:
    assert extract_extras({}) == {
        "filters": [],
        "extras": {},
        "applied_time_extras": {},
    }


def test_is_defined_and_sanitize_clause() -> None:
    assert is_defined(None) is False
    assert is_defined(0) is True
    assert sanitize_clause(None) == ""  # type: ignore[arg-type]
    assert sanitize_clause("a = 1") == "(a = 1)"
    assert sanitize_clause("a = 1 -- comment") == "(a = 1 -- comment\n)"


def test_operator_predicates() -> None:
    assert is_unary_operator("IS NULL") is True
    assert is_binary_operator("==") is True
    assert is_set_operator("IN") is True
    assert is_unary_operator("==") is False


def test_convert_filter() -> None:
    assert convert_filter({"subject": "ds", "operator": "IS NULL"}) == {
        "col": "ds",
        "op": "IS NULL",
    }
    assert convert_filter(
        {"subject": "num", "operator": "==", "comparator": 1},
    ) == {"col": "num", "op": "==", "val": 1}
    assert convert_filter({"subject": "num", "operator": "=="}) == {
        "col": "num",
        "op": "==",
    }
    assert convert_filter(
        {"subject": "gender", "operator": "IN", "comparator": ["boy"]},
    ) == {"col": "gender", "op": "IN", "val": ["boy"]}


def test_process_filters() -> None:
    assert is_simple_adhoc_filter({"expressionType": "SIMPLE"}) is True

    result = process_filters(
        {
            "filters": [{"col": "ds", "op": "IN", "val": ["a"]}],
            "where": "1 = 1",
            "adhoc_filters": [
                {
                    "expressionType": "SIMPLE",
                    "clause": "WHERE",
                    "subject": "num",
                    "operator": ">",
                    "comparator": 1,
                },
                {
                    "expressionType": "SIMPLE",
                    "clause": "HAVING",
                    "subject": "num",
                    "operator": ">",
                    "comparator": 1,
                },
                {
                    "expressionType": "SQL",
                    "clause": "WHERE",
                    "sqlExpression": "gender = 'boy'",
                },
                {
                    "expressionType": "SQL",
                    "clause": "HAVING",
                    "sqlExpression": "SUM(num) > 1",
                },
            ],
        }
    )

    assert result == {
        "filters": [
            {"col": "ds", "op": "IN", "val": ["a"]},
            {"col": "num", "op": ">", "val": 1},
        ],
        "extras": {
            "having": "(SUM(num) > 1)",
            "where": "(1 = 1) AND (gender = 'boy')",
        },
    }


def test_build_query_object() -> None:
    query_object = build_query_object(
        {
            "datasource": "1__table",
            "metrics": ["count"],
            "groupby": ["gender"],
            "row_limit": "100",
            "row_offset": "10",
            "time_range": "Last week",
            "granularity": "ds",
            "series_limit_metric": "count",
            "extra_form_data": {
                "time_grain": "P1D",
                "filters": [{"col": "ds", "op": "IN", "val": ["a"]}],
                "custom_form_data": {"foo": "bar"},
            },
        }
    )

    assert query_object["columns"] == ["gender"]
    assert query_object["metrics"] == ["count"]
    assert query_object["row_limit"] == 100
    assert query_object["row_offset"] == 10
    assert query_object["order_desc"] is True
    assert query_object["series_limit"] == 0
    assert query_object["time_grain"] == "P1D"
    assert query_object["series_limit_metric"] == "count"
    assert query_object["filters"] == [{"col": "ds", "op": "IN", "val": ["a"]}]
    assert query_object["custom_form_data"] == {"foo": "bar"}


def test_build_query_object_with_limit_and_invalid_series_limit_metric() -> None:
    query_object = build_query_object(
        {
            "datasource": "1__table",
            "limit": "10",
            "series_limit_metric": {"expressionType": "OTHER"},
            "timeseries_limit_metric": "count",
            "order_desc": False,
        }
    )

    assert query_object["series_limit"] == 10
    assert query_object["series_limit_metric"] == "count"
    assert query_object["order_desc"] is False


def test_omit() -> None:
    assert omit({"a": 1, "b": 2}, ["b"]) == {"a": 1}


def test_normalize_time_column_for_physical_column() -> None:
    query_object = normalize_time_column(
        {"x_axis": "ds"},
        {
            "columns": ["ds", "gender"],
            "extras": {"time_grain_sqla": "P1D"},
            "is_timeseries": True,
        },
    )

    assert "is_timeseries" not in query_object
    assert query_object["columns"][0] == {
        "columnType": "BASE_AXIS",
        "sqlExpression": "ds",
        "label": "ds",
        "expressionType": "SQL",
        "timeGrain": "P1D",
    }


def test_normalize_time_column_for_adhoc_column() -> None:
    query_object = normalize_time_column(
        {"x_axis": ADHOC_COLUMN},
        {"columns": [ADHOC_COLUMN], "extras": {"time_grain_sqla": "P1D"}},
    )

    assert query_object["columns"][0] == {
        **ADHOC_COLUMN,
        "columnType": "BASE_AXIS",
        "timeGrain": "P1D",
    }


def test_normalize_time_column_without_x_axis() -> None:
    query_object = {"columns": ["ds"]}

    assert normalize_time_column({}, query_object) is query_object
    assert normalize_time_column({"x_axis": "other"}, query_object) is query_object


def test_build_query_context() -> None:
    context = build_query_context({"datasource": "1__table", "metrics": ["count"]})

    assert context["datasource"] == {"id": 1, "type": "table"}
    assert context["force"] is False
    assert context["result_format"] == "json"
    assert context["result_type"] == "full"
    assert len(context["queries"]) == 1


def test_build_query_context_with_custom_build_query() -> None:
    def build_query(query_object: dict[str, Any]) -> list[dict[str, Any]]:
        return [{**query_object, "post_processing": [None, {"operation": "flatten"}]}]

    context = build_query_context(
        {"datasource": "1__table", "x_axis": "ds", "groupby": ["ds"]},
        build_query,
    )

    assert context["queries"][0]["post_processing"] == [{"operation": "flatten"}]
    assert context["queries"][0]["columns"][0]["columnType"] == "BASE_AXIS"


def test_build_query_context_with_options_dict() -> None:
    context = build_query_context(
        {"datasource": "1__table", "metric": "count"},
        {"query_fields": {"metric": "metrics"}},
    )

    assert context["queries"][0]["metrics"] == ["count"]


def test_rolling_window_operator() -> None:
    query_object = {"metrics": ["count", {"label": "Total"}]}

    assert rolling_window_operator({"rolling_type": "cumsum"}, query_object) == {
        "operation": "cum",
        "options": {"operator": "sum", "columns": {"count": "count", "Total": "Total"}},
    }

    assert rolling_window_operator(
        {"rolling_type": "mean", "rolling_periods": "7", "min_periods": "1"},
        {"metrics": ["count"]},
    ) == {
        "operation": "rolling",
        "options": {
            "rolling_type": "mean",
            "window": 7,
            "min_periods": 1,
            "columns": {"count": "count"},
        },
    }

    assert rolling_window_operator({}, query_object) is None


def test_rolling_window_operator_with_time_comparison() -> None:
    operator = rolling_window_operator(
        {
            "rolling_type": "cumsum",
            "comparison_type": "values",
            "time_compare": ["1 year ago"],
        },
        {"metrics": ["count"]},
    )

    assert operator is not None
    assert operator["options"]["columns"] == {
        "count": "count",
        "count__1 year ago": "count__1 year ago",
    }


def test_time_compare_operator() -> None:
    form_data = {"comparison_type": "difference", "time_compare": ["1 year ago"]}
    query_object = {"metrics": ["count"]}

    assert time_compare_operator(form_data, query_object) == {
        "operation": "compare",
        "options": {
            "source_columns": ["count"],
            "compare_columns": ["count__1 year ago"],
            "compare_type": "difference",
            "drop_original_columns": True,
        },
    }

    assert (
        time_compare_operator({**form_data, "comparison_type": "values"}, query_object)
        is None
    )


def test_resample_operator() -> None:
    assert resample_operator(
        {"resample_method": "zerofill", "resample_rule": "1D"}, {}
    ) == {
        "operation": "resample",
        "options": {"method": "asfreq", "rule": "1D", "fill_value": 0},
    }
    assert resample_operator(
        {"resample_method": "ffill", "resample_rule": "1D"}, {}
    ) == {
        "operation": "resample",
        "options": {"method": "ffill", "rule": "1D", "fill_value": None},
    }
    assert resample_operator({"resample_method": "ffill"}, {}) is None


def test_rename_operator() -> None:
    assert rename_operator(
        {"x_axis": "ds", "truncate_metric": True},
        {"metrics": ["count"], "columns": ["gender"]},
    ) == {
        "operation": "rename",
        "options": {"columns": {"count": None}, "level": 0, "inplace": True},
    }

    assert (
        rename_operator({"x_axis": "ds"}, {"metrics": ["count"], "columns": ["gender"]})
        is None
    )
    assert (
        rename_operator(
            {
                "x_axis": "ds",
                "truncate_metric": True,
                "comparison_type": "difference",
                "time_compare": ["1 year ago"],
            },
            {"metrics": ["count"], "columns": ["gender"]},
        )
        is None
    )


def test_rename_operator_with_time_comparison_values() -> None:
    operator = rename_operator(
        {
            "x_axis": "ds",
            "truncate_metric": True,
            "comparison_type": "values",
            "time_compare": ["1 year ago"],
        },
        {"metrics": ["count"], "series_columns": ["gender"]},
    )

    assert operator is not None
    assert operator["options"]["columns"] == {
        "count__1 year ago": "1 year ago",
        "count": None,
    }


def test_contribution_operator() -> None:
    assert contribution_operator({"contributionMode": "row"}, {}, ["1 year ago"]) == {
        "operation": "contribution",
        "options": {"orientation": "row", "time_shifts": ["1 year ago"]},
    }
    assert contribution_operator({}, {}, None) is None


def test_sort_operator() -> None:
    assert sort_operator(
        {"x_axis": "ds", "x_axis_sort": "ds", "x_axis_sort_asc": True}, {}
    ) == {"operation": "sort", "options": {"is_sort_index": True, "ascending": True}}

    assert sort_operator(
        {
            "x_axis": "ds",
            "metrics": ["count"],
            "x_axis_sort": "count",
            "x_axis_sort_asc": False,
        },
        {},
    ) == {"operation": "sort", "options": {"by": "count", "ascending": False}}

    assert sort_operator({"x_axis": "ds", "x_axis_sort": "unknown"}, {}) is None
    assert (
        sort_operator(
            {
                "x_axis": "ds",
                "x_axis_sort": "ds",
                "x_axis_sort_asc": True,
                "groupby": ["gender"],
            },
            {},
        )
        is None
    )


def test_flatten_operator() -> None:
    assert flatten_operator({}, {}) == {"operation": "flatten"}


def test_prophet_operator() -> None:
    assert prophet_operator(
        {
            "x_axis": "ds",
            "forecastEnabled": True,
            "forecastPeriods": "10",
            "forecastInterval": "0.8",
            "time_grain_sqla": "P1D",
            "forecastSeasonalityYearly": True,
            "forecastSeasonalityWeekly": False,
            "forecastSeasonalityDaily": None,
        },
        {},
    ) == {
        "operation": "prophet",
        "options": {
            "time_grain": "P1D",
            "periods": 10,
            "confidence_interval": 0.8,
            "yearly_seasonality": True,
            "weekly_seasonality": False,
            "daily_seasonality": None,
            "index": "ds",
        },
    }

    operator = prophet_operator(
        {
            "x_axis": "ds",
            "forecastEnabled": True,
            "forecastPeriods": "nope",
            "forecastInterval": "nope",
        },
        {},
    )
    assert operator["options"]["periods"] == 0
    assert operator["options"]["confidence_interval"] == 0.0

    assert prophet_operator({"forecastEnabled": True}, {}) is None


def test_rank_operator() -> None:
    assert rank_operator({}, {}, {"metric": "count", "group_by": None}) == {
        "operation": "rank",
        "options": {"metric": "count"},
    }
    assert rank_operator({}, {}, {"group_by": "gender"}) == {
        "operation": "rank",
        "options": {"group_by": "gender"},
    }


def test_drop_none_values() -> None:
    assert drop_none_values({"a": 1, "b": None}) == {"a": 1}


def test_histogram_operator() -> None:
    assert histogram_operator(
        {
            "bins": "10",
            "column": ADHOC_COLUMN,
            "groupby": ["gender"],
            "cumulative": True,
            "normalize": None,
        },
        {},
    ) == {
        "operation": "histogram",
        "options": {
            "column": "Date",
            "groupby": ["gender"],
            "bins": 10,
            "cumulative": True,
        },
    }

    assert (
        histogram_operator({"column": "num", "bins": "nope"}, {})["options"]["bins"]
        == 5
    )


def test_retain_form_data_suffix() -> None:
    assert retain_form_data_suffix(
        {"metrics": ["count"], "metrics_b": ["sum__num"], "row_limit": 10},
        "_b",
    ) == {"metrics": ["sum__num"], "row_limit": 10}


def test_remove_form_data_suffix() -> None:
    assert remove_form_data_suffix(
        {"metrics": ["count"], "metrics_b": ["sum__num"]},
        "_b",
    ) == {"metrics": ["count"]}
