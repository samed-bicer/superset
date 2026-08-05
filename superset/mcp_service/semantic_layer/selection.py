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

"""Shared data source selection helpers for semantic layer MCP tools.

Semantic layer tools accept either a built-in ``dataset_id`` or an external
``view_id``; these helpers hold the validation and dataset loading that would
otherwise be repeated in every tool.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from superset.mcp_service.semantic_layer.schemas import SemanticLayerError

if TYPE_CHECKING:
    from superset.connectors.sqla.models import SqlaTable

DEFAULT_MISSING_SELECTION_ERROR = (
    "Provide either dataset_id (built-in) or view_id (external)."
)
BOTH_SELECTED_ERROR = "Provide only one of dataset_id or view_id, not both."


def validate_datasource_selection(
    dataset_id: int | None,
    view_id: int | None,
    *,
    missing_error: str = DEFAULT_MISSING_SELECTION_ERROR,
) -> SemanticLayerError | None:
    """Validate that exactly one of ``dataset_id``/``view_id`` was provided.

    :param dataset_id: built-in dataset id from the request, if any
    :param view_id: external semantic view id from the request, if any
    :param missing_error: message used when neither id is provided
    :returns: an error to return to the caller, or None when the selection is
        valid
    """
    if dataset_id is None and view_id is None:
        return SemanticLayerError.create(
            error=missing_error,
            error_type="ValidationError",
        )
    if dataset_id is not None and view_id is not None:
        return SemanticLayerError.create(
            error=BOTH_SELECTED_ERROR,
            error_type="ValidationError",
        )
    return None


def load_dataset(dataset_id: int, action: str) -> SqlaTable | None:
    """Load a dataset with its columns and metrics eagerly loaded.

    :param dataset_id: id of the dataset to load
    :param action: event logger action name for the lookup
    :returns: the dataset, or None when no dataset has that id
    """
    from sqlalchemy.orm import subqueryload

    from superset.connectors.sqla.models import SqlaTable
    from superset.daos.dataset import DatasetDAO
    from superset.extensions import event_logger

    with event_logger.log_context(action=action):
        return DatasetDAO.find_by_id(
            dataset_id,
            query_options=[
                subqueryload(SqlaTable.columns),
                subqueryload(SqlaTable.metrics),
            ],
        )
