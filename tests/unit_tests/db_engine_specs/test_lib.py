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

from pathlib import Path
from typing import Any, cast

import yaml
from pytest_mock import MockerFixture

from superset.constants import TimeGrain
from superset.db_engine_specs.base import (
    BaseEngineSpec,
    DatabaseCategory,
    DBEngineSpecMetadata,
)
from superset.db_engine_specs.lib import (
    calculate_support_level,
    diagnose,
    format_markdown_table,
    generate_feature_tables,
    generate_focused_table,
    generate_table,
    generate_yaml_docs,
    get_documentation_metadata,
    get_name,
    has_custom_method,
    infer_category,
)
from superset.db_engine_specs.sqlite import SqliteEngineSpec


def test_has_custom_method_when_overridden() -> None:
    class CustomSpec(BaseEngineSpec):
        @classmethod
        def get_function_names(cls, database: Any) -> list[str]:
            return ["foo"]

    assert has_custom_method(CustomSpec, "get_function_names") is True


def test_has_custom_method_when_inherited() -> None:
    class PlainSpec(BaseEngineSpec):
        pass

    assert has_custom_method(PlainSpec, "get_function_names") is False


def test_has_custom_method_when_method_is_missing() -> None:
    assert has_custom_method(BaseEngineSpec, "does_not_exist") is False


def test_get_name_prefers_engine_name() -> None:
    class NamedSpec(BaseEngineSpec):
        engine = "named"
        engine_name = "Named Database"

    class UnnamedSpec(BaseEngineSpec):
        engine = "unnamed"
        engine_name = None

    assert get_name(NamedSpec) == "Named Database"
    assert get_name(UnnamedSpec) == "unnamed"


def test_diagnose_reports_capabilities_and_score() -> None:
    output = diagnose(SqliteEngineSpec)

    assert output["module"] == "superset.db_engine_specs.sqlite"
    assert output["joins"] is True
    assert output["subqueries"] is True
    assert set(output["time_grains"]) == {grain.name for grain in TimeGrain}
    assert output["max_score"] == len(TimeGrain) + 10 * 18
    assert 0 < output["score"] <= output["max_score"]


def test_diagnose_sql_validation_only_for_supported_engines() -> None:
    from superset.db_engine_specs.postgres import PostgresEngineSpec

    assert diagnose(PostgresEngineSpec)["sql_validation"] is True
    assert diagnose(SqliteEngineSpec)["sql_validation"] is False


def test_format_markdown_table() -> None:
    table = format_markdown_table(["A", "B"], [[1, 2], ["x", "y"]])

    assert table == "\n".join(
        [
            "| A | B |",
            "| --- | --- |",
            "| 1 | 2 |",
            "| x | y |",
        ]
    )


def test_generate_focused_table_sorts_and_extracts_values() -> None:
    info = {
        "Zeta": {"joins": True},
        "Alpha": {"joins": False},
    }

    table, excluded = generate_focused_table(info, ["joins"], ["JOINs"])

    assert excluded == []
    assert table.splitlines()[2:] == ["| Alpha | False |", "| Zeta | True |"]


def test_generate_focused_table_preserves_order_and_filters() -> None:
    info = {
        "Zeta": {"joins": True},
        "Alpha": {"joins": False},
    }

    table, excluded = generate_focused_table(
        info,
        ["joins"],
        ["JOINs"],
        filter_fn=lambda db_info: db_info["joins"],
        preserve_order=True,
    )

    assert excluded == ["Alpha"]
    assert table.splitlines()[2:] == ["| Zeta | True |"]


def test_generate_focused_table_with_value_extractor() -> None:
    info = {"Alpha": {"time_grains": {"DAY": True}}}

    table, _ = generate_focused_table(
        info,
        ["DAY"],
        ["DAY"],
        value_extractor=lambda db_info, key: db_info["time_grains"].get(key, False),
    )

    assert table.splitlines()[2] == "| Alpha | True |"


def test_generate_focused_table_when_everything_is_filtered_out() -> None:
    info = {"Alpha": {"joins": False}}

    table, excluded = generate_focused_table(
        info,
        ["joins"],
        ["JOINs"],
        filter_fn=lambda db_info: db_info["joins"],
    )

    assert table == ""
    assert excluded == ["Alpha"]


def test_calculate_support_level() -> None:
    db_info = {"a": True, "b": False}

    assert calculate_support_level(db_info, []) == "Not supported"
    assert calculate_support_level(db_info, ["a"]) == "Supported"
    assert calculate_support_level(db_info, ["b"]) == "Not supported"
    assert calculate_support_level(db_info, ["a", "b"]) == "Partial"


def test_calculate_support_level_for_time_grains() -> None:
    db_info = {"time_grains": {"DAY": True, "WEEK": False}}

    assert calculate_support_level(db_info, ["time_grains.DAY"]) == "Supported"
    assert (
        calculate_support_level(db_info, ["time_grains.DAY", "time_grains.WEEK"])
        == "Partial"
    )


def test_infer_category() -> None:
    assert infer_category("Amazon Athena") == DatabaseCategory.CLOUD_AWS
    assert infer_category("Google BigQuery") == DatabaseCategory.CLOUD_GCP
    assert infer_category("Microsoft SQL Server") == DatabaseCategory.CLOUD_AZURE
    assert infer_category("Snowflake") == DatabaseCategory.CLOUD_DATA_WAREHOUSES
    assert infer_category("Apache Druid") == DatabaseCategory.APACHE_PROJECTS
    assert infer_category("PostgreSQL") == DatabaseCategory.TRADITIONAL_RDBMS
    assert infer_category("ClickHouse") == DatabaseCategory.ANALYTICAL_DATABASES
    assert infer_category("Elasticsearch") == DatabaseCategory.SEARCH_NOSQL
    assert infer_category("Trino") == DatabaseCategory.QUERY_ENGINES
    assert infer_category("Some Unknown DB") == DatabaseCategory.OTHER


def test_get_documentation_metadata_from_spec() -> None:
    class SpecWithMetadata(BaseEngineSpec):
        engine = "custom"
        metadata = {"description": "A database", "pypi_packages": ["driver"]}

    result = get_documentation_metadata(SpecWithMetadata, "PostgreSQL")

    assert result["description"] == "A database"
    assert result["category"] == DatabaseCategory.TRADITIONAL_RDBMS
    # the spec metadata is not mutated
    assert "category" not in SpecWithMetadata.metadata


def test_get_documentation_metadata_keeps_explicit_category() -> None:
    class SpecWithCategory(BaseEngineSpec):
        engine = "custom"

    SpecWithCategory.metadata = cast(
        DBEngineSpecMetadata,
        {"category": DatabaseCategory.OTHER},
    )

    result = get_documentation_metadata(SpecWithCategory, "PostgreSQL")

    assert result["category"] == DatabaseCategory.OTHER


def test_get_documentation_metadata_fallback() -> None:
    class SpecWithoutMetadata(BaseEngineSpec):
        engine = "custom"
        sqlalchemy_uri_placeholder = "custom://host"

    result = get_documentation_metadata(SpecWithoutMetadata, "Trino")

    assert result == {
        "pypi_packages": [],
        "connection_string": "custom://host",
        "category": DatabaseCategory.QUERY_ENGINES,
    }


def test_generate_table_has_a_row_per_feature() -> None:
    rows = generate_table()

    header, module_row = rows[0], rows[1]
    assert header[0] == "Feature"
    assert module_row[0] == "Module"
    assert all(module.startswith("superset") for module in module_row[1:])
    assert rows[-1][0] == "Score"
    assert all(len(row) == len(header) for row in rows)


def test_generate_feature_tables_includes_all_sections() -> None:
    output = generate_feature_tables()

    for section in (
        "### Feature Overview",
        "### Database Information",
        "### SQL Capabilities",
        "### Time Grains – Common",
        "### Time Grains – Extended",
        "### Core Platform & Metadata Features",
        "### Operational & Advanced Features",
    ):
        assert section in output


def test_generate_yaml_docs_returns_documented_specs(mocker: MockerFixture) -> None:
    class ThirdPartySpec(BaseEngineSpec):
        engine = "thirdparty"
        engine_name = "Third Party"

    ThirdPartySpec.__module__ = "thirdparty.db_engine_specs"

    mocker.patch(
        "superset.db_engine_specs.lib.load_engine_specs",
        return_value=[SqliteEngineSpec, ThirdPartySpec],
    )

    docs = generate_yaml_docs()

    assert list(docs) == ["SQLite"]
    assert docs["SQLite"]["engine"] == "sqlite"
    assert docs["SQLite"]["documentation"]["category"]


def test_generate_yaml_docs_skips_base_specs(mocker: MockerFixture) -> None:
    class ProductSpec(BaseEngineSpec):
        engine = "product"
        engine_name = "Shared Name"

    class SharedBaseSpec(BaseEngineSpec):
        engine = ""
        engine_name = "Shared Name"

    ProductSpec.__module__ = SharedBaseSpec.__module__ = "superset.db_engine_specs.test"

    mocker.patch(
        "superset.db_engine_specs.lib.load_engine_specs",
        return_value=[ProductSpec, SharedBaseSpec],
    )

    docs = generate_yaml_docs()

    assert docs["Shared Name"]["engine"] == "product"


def test_generate_yaml_docs_writes_files(
    mocker: MockerFixture,
    tmp_path: Path,
) -> None:
    mocker.patch(
        "superset.db_engine_specs.lib.load_engine_specs",
        return_value=[SqliteEngineSpec],
    )

    generate_yaml_docs(str(tmp_path))

    with open(tmp_path / "sqlite.yaml") as file:
        assert list(yaml.safe_load(file)) == ["SQLite"]
    with open(tmp_path / "_index.yaml") as file:
        assert list(yaml.safe_load(file)) == ["SQLite"]
