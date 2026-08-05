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

import ast
import urllib.error
from pathlib import Path
from typing import Any

import pytest
from pytest_mock import MockerFixture

from superset.db_engine_specs import lint_metadata
from superset.db_engine_specs.lint_metadata import (
    _eval_ast_dict,
    _eval_ast_value,
    analyze_spec,
    check_pypi_package,
    generate_markdown_report,
    get_all_engine_specs,
    get_all_engine_specs_ast,
    main,
    MetadataReport,
    OPTIONAL_FIELDS,
    print_report,
    RECOMMENDED_FIELDS,
    REQUIRED_FIELDS,
    validate_pypi_packages,
)
from superset.utils import json

COMPLETE_METADATA = {
    **dict.fromkeys(REQUIRED_FIELDS, "value"),
    **dict.fromkeys(RECOMMENDED_FIELDS, "value"),
    **dict.fromkeys(OPTIONAL_FIELDS, "value"),
}


@pytest.fixture(autouse=True)
def clear_pypi_cache() -> None:
    lint_metadata._pypi_cache.clear()


def build_report(**kwargs: Any) -> MetadataReport:
    defaults: dict[str, Any] = {
        "engine_name": "Test",
        "module": "test",
        "has_metadata": True,
        "present_fields": set(),
        "missing_required": set(),
        "missing_recommended": set(),
        "missing_optional": set(),
        "completeness_score": 100.0,
    }
    return MetadataReport(**{**defaults, **kwargs})


def test_check_pypi_package_strips_specifiers(mocker: MockerFixture) -> None:
    urlopen = mocker.patch("urllib.request.urlopen")
    urlopen.return_value.__enter__.return_value.status = 200

    assert check_pypi_package("some-driver[extra]>=1.0") is True
    assert urlopen.call_args[0][0].full_url == "https://pypi.org/pypi/some-driver/json"


def test_check_pypi_package_caches_results(mocker: MockerFixture) -> None:
    urlopen = mocker.patch("urllib.request.urlopen")
    urlopen.return_value.__enter__.return_value.status = 200

    assert check_pypi_package("driver") is True
    assert check_pypi_package("driver") is True
    assert urlopen.call_count == 1


def test_check_pypi_package_when_request_fails(mocker: MockerFixture) -> None:
    mocker.patch(
        "urllib.request.urlopen",
        side_effect=urllib.error.URLError("boom"),
    )

    assert check_pypi_package("missing-driver") is False


def test_validate_pypi_packages(mocker: MockerFixture) -> None:
    mocker.patch(
        "superset.db_engine_specs.lint_metadata.check_pypi_package",
        side_effect=lambda package, timeout: package == "good",
    )

    assert validate_pypi_packages(["good", "bad"]) == (["good"], ["bad"])


def test_analyze_spec_without_metadata() -> None:
    report = analyze_spec({"class_name": "FooEngineSpec", "module": "foo"})

    assert report.engine_name == "FooEngineSpec"
    assert report.has_metadata is False
    assert report.missing_required == set(REQUIRED_FIELDS)
    assert report.completeness_score == 0.0
    assert report.limitations is None


def test_analyze_spec_with_complete_metadata() -> None:
    report = analyze_spec(
        {
            "engine_name": "Foo",
            "module": "foo",
            "metadata": {**COMPLETE_METADATA, "limitations": ["no JOINs"]},
        }
    )

    assert report.has_metadata is True
    assert report.missing_required == set()
    assert report.completeness_score == 100.0
    assert report.limitations == ["no JOINs"]


def test_analyze_spec_with_unparseable_metadata() -> None:
    report = analyze_spec({"engine_name": "Foo", "metadata": {"_unparseable": True}})

    assert report.has_metadata is False
    assert report.module == "unknown"
    assert report.present_fields == set()


def test_analyze_spec_partial_metadata_score() -> None:
    report = analyze_spec(
        {"engine_name": "Foo", "metadata": dict.fromkeys(REQUIRED_FIELDS, "value")}
    )

    assert report.completeness_score == 60.0
    assert report.missing_recommended == set(RECOMMENDED_FIELDS)


def test_analyze_spec_validates_pypi_packages(mocker: MockerFixture) -> None:
    mocker.patch(
        "superset.db_engine_specs.lint_metadata.validate_pypi_packages",
        return_value=([], ["nope"]),
    )

    report = analyze_spec(
        {"engine_name": "Foo", "metadata": {"pypi_packages": ["nope"]}},
        check_pypi=True,
    )

    assert report.invalid_packages == ["nope"]


def test_metadata_report_to_dict() -> None:
    report = build_report(present_fields={"b", "a"}, missing_required={"c"})

    assert report.to_dict() == {
        "engine_name": "Test",
        "module": "test",
        "has_metadata": True,
        "present_fields": ["a", "b"],
        "missing_required": ["c"],
        "missing_recommended": [],
        "missing_optional": [],
        "completeness_score": 100.0,
    }


def test_metadata_report_to_dict_with_optional_details() -> None:
    report = build_report(invalid_packages=["bad"], limitations=["no JOINs"])

    result = report.to_dict()

    assert result["invalid_packages"] == ["bad"]
    assert result["limitations"] == ["no JOINs"]


def test_eval_ast_value_handles_literals() -> None:
    def parse(source: str) -> Any:
        return _eval_ast_value(ast.parse(source, mode="eval").body)

    assert parse("'foo'") == "foo"
    assert parse("42") == 42
    assert parse("['a', 1]") == ["a", 1]
    assert parse("('a', 1)") == ("a", 1)
    assert parse("{'a': 1}") == {"a": 1}
    assert parse("DatabaseCategory") == "DatabaseCategory"
    assert parse("DatabaseCategory.TRADITIONAL_RDBMS") == (
        "DatabaseCategory.TRADITIONAL_RDBMS"
    )
    assert parse("'foo' + 'bar'") == "foobar"
    assert parse("'foo' + 1") is None
    assert parse("f'{foo}'") == "<f-string>"
    assert parse("lambda: 1") is None


def test_eval_ast_dict_ignores_unpacking_and_non_dicts() -> None:
    node = ast.parse("{'a': 1, **other}", mode="eval").body

    assert _eval_ast_dict(node) == {"a": 1}
    assert _eval_ast_dict(ast.parse("[]", mode="eval").body) == {}


def test_get_all_engine_specs_ast_parses_specs(
    mocker: MockerFixture,
    tmp_path: Path,
) -> None:
    (tmp_path / "not_python.txt").write_text("nope")
    (tmp_path / "base.py").write_text("class SkippedEngineSpec: pass")
    (tmp_path / "broken.py").write_text("def (")
    (tmp_path / "foo.py").write_text(
        "\n".join(
            [
                "class FooBaseEngineSpec(BaseEngineSpec):",
                '    engine = ""',
                "",
                "class FooMixinEngineSpec(BaseEngineSpec):",
                "    pass",
                "",
                "class NotASpec:",
                "    pass",
                "",
                "class FooEngineSpec(FooBaseEngineSpec):",
                '    engine = "foo"',
                '    engine_name = "Foo DB"',
                "    metadata = {",
                '        "description": "Foo",',
                '        "categories": [DatabaseCategory.OTHER],',
                "    }",
            ]
        )
    )
    (tmp_path / "bar.py").write_text(
        "\n".join(
            [
                "class BarEngineSpec(BaseEngineSpec):",
                '    engine = "bar"',
                "    metadata = compute_metadata()",
            ]
        )
    )

    mocker.patch.object(
        lint_metadata,
        "__file__",
        str(tmp_path / "lint_metadata.py"),
    )

    specs = get_all_engine_specs_ast()

    assert [spec["engine_name"] for spec in specs] == ["BarEngineSpec", "Foo DB"]
    foo = specs[1]
    assert foo["class_name"] == "FooEngineSpec"
    assert foo["module"] == "foo"
    assert foo["metadata"]["categories"] == ["DatabaseCategory.OTHER"]
    assert specs[0]["metadata"] == {}


def test_get_all_engine_specs_skips_base_classes(mocker: MockerFixture) -> None:
    class BaseEngineSpec:
        engine_name = "Base"

    class FooEngineSpec:
        engine_name = "Foo"

    mocker.patch(
        "superset.db_engine_specs.load_engine_specs",
        return_value=[FooEngineSpec, BaseEngineSpec],
    )

    assert get_all_engine_specs() == [FooEngineSpec]


def test_print_report(capsys: pytest.CaptureFixture[str]) -> None:
    reports = [
        build_report(engine_name="Complete", present_fields=set(REQUIRED_FIELDS)),
        build_report(
            engine_name="NeedsWork",
            completeness_score=50.0,
            missing_required={"description"},
            missing_recommended={"logo"},
        ),
        build_report(
            engine_name="NoMetadata",
            has_metadata=False,
            completeness_score=0.0,
            missing_required=set(REQUIRED_FIELDS),
        ),
        build_report(engine_name="BadPackages", invalid_packages=["nope"]),
    ]

    print_report(reports, verbose=True)

    out = capsys.readouterr().out
    assert "Total engine specs:     4" in out
    assert "Complete" in out
    assert "missing required: description" in out
    assert "missing recommended: logo" in out
    assert "NoMetadata (test.py)" in out
    assert "BadPackages: nope" in out
    assert "Optional fields:" in out


def test_generate_markdown_report() -> None:
    reports = [
        build_report(engine_name="Complete"),
        build_report(
            engine_name="NeedsWork",
            completeness_score=50.0,
            missing_required={"description"},
        ),
    ]

    report = generate_markdown_report(reports)

    assert "# Database Metadata Completeness Report" in report
    assert "- **Total engine specs:** 2" in report
    assert "| NeedsWork | test.py | 50% | description | ✓ |" in report
    assert "- Complete (100%)" in report


def test_main_json_output(
    mocker: MockerFixture,
    capsys: pytest.CaptureFixture[str],
) -> None:
    mocker.patch(
        "superset.db_engine_specs.lint_metadata.get_all_engine_specs_ast",
        return_value=[{"engine_name": "Foo", "metadata": COMPLETE_METADATA}],
    )
    mocker.patch("sys.argv", ["lint_metadata.py", "--json"])

    assert main() == 0

    payload = json.loads(capsys.readouterr().out)
    assert payload["summary"] == {
        "total": 1,
        "with_metadata": 1,
        "all_required": 1,
        "average_score": 100.0,
    }
    assert payload["reports"][0]["engine_name"] == "Foo"


def test_main_markdown_output_to_file(
    mocker: MockerFixture,
    tmp_path: Path,
) -> None:
    mocker.patch(
        "superset.db_engine_specs.lint_metadata.get_all_engine_specs_ast",
        return_value=[{"engine_name": "Foo", "metadata": COMPLETE_METADATA}],
    )
    output = tmp_path / "report.md"
    mocker.patch(
        "sys.argv",
        ["lint_metadata.py", "--markdown", "--output", str(output)],
    )

    assert main() == 0
    assert "# Database Metadata Completeness Report" in output.read_text()


def test_main_without_specs(
    mocker: MockerFixture,
    capsys: pytest.CaptureFixture[str],
) -> None:
    mocker.patch(
        "superset.db_engine_specs.lint_metadata.get_all_engine_specs_ast",
        return_value=[],
    )
    mocker.patch("sys.argv", ["lint_metadata.py"])

    assert main() == 1
    assert "No engine specs found." in capsys.readouterr().err


def test_main_strict_fails_on_incomplete_metadata(mocker: MockerFixture) -> None:
    mocker.patch(
        "superset.db_engine_specs.lint_metadata.get_all_engine_specs_ast",
        return_value=[{"engine_name": "Foo", "metadata": {"description": "Foo"}}],
    )
    mocker.patch("sys.argv", ["lint_metadata.py", "--strict"])

    assert main() == 1


def test_main_strict_ignores_specs_without_metadata(mocker: MockerFixture) -> None:
    mocker.patch(
        "superset.db_engine_specs.lint_metadata.get_all_engine_specs_ast",
        return_value=[{"engine_name": "Foo"}],
    )
    mocker.patch("sys.argv", ["lint_metadata.py", "--strict"])

    assert main() == 0


def test_main_strict_fails_on_invalid_pypi_packages(mocker: MockerFixture) -> None:
    mocker.patch(
        "superset.db_engine_specs.lint_metadata.get_all_engine_specs_ast",
        return_value=[
            {
                "engine_name": "Foo",
                "metadata": {**COMPLETE_METADATA, "pypi_packages": ["nope"]},
            }
        ],
    )
    mocker.patch(
        "superset.db_engine_specs.lint_metadata.validate_pypi_packages",
        return_value=([], ["nope"]),
    )
    mocker.patch("sys.argv", ["lint_metadata.py", "--strict", "--check-pypi"])

    assert main() == 1
