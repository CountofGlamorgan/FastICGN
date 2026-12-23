# Copyright (c) 2026 Chonglang Wang
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Re-export of FastICGN's raw, raw-pack (``.ocraw``), and CSV I/O helpers."""

from __future__ import annotations

import sys
from pathlib import Path

try:
    import fasticgn_io as _io
except ImportError:  # pragma: no cover - editable/source checkout without pip install
    _pipeline_dir = str(Path(__file__).resolve().parents[2] / "pipeline")
    if _pipeline_dir not in sys.path:
        sys.path.insert(0, _pipeline_dir)
    import fasticgn_io as _io

CSV_FIELD_ORDER = _io.CSV_FIELD_ORDER
CSV_RECORD_DTYPE = _io.CSV_RECORD_DTYPE
CsvFormatError = _io.CsvFormatError
RAW_DTYPE = _io.RAW_DTYPE
RAW_FORMAT = _io.RAW_FORMAT
RAW_PACK_FILE_NAME = _io.RAW_PACK_FILE_NAME
RAW_PACK_FORMAT = _io.RAW_PACK_FORMAT
RAW_PACK_FRAME_DTYPE = _io.RAW_PACK_FRAME_DTYPE
RAW_PACK_FRAME_SECOND52_DTYPE = _io.RAW_PACK_FRAME_SECOND52_DTYPE
RAW_PACK_FRAME_UNCERT44_DTYPE = _io.RAW_PACK_FRAME_UNCERT44_DTYPE
RAW_PACK_SCHEMAS = _io.RAW_PACK_SCHEMAS
RAW_PACK_SCHEMA_FIRST28 = _io.RAW_PACK_SCHEMA_FIRST28
RAW_PACK_SCHEMA_FIRST_UNCERT44 = _io.RAW_PACK_SCHEMA_FIRST_UNCERT44
RAW_PACK_SCHEMA_SECOND52 = _io.RAW_PACK_SCHEMA_SECOND52
RAW_PACK_GRID_DTYPE = _io.RAW_PACK_GRID_DTYPE
RAW_PACK_HEADER_BYTES = _io.RAW_PACK_HEADER_BYTES
RAW_PACK_MAGIC = _io.RAW_PACK_MAGIC
RAW_PACK_MANIFEST_NAME = _io.RAW_PACK_MANIFEST_NAME
RAW_PACK_RECORD_BYTES = _io.RAW_PACK_RECORD_BYTES
RECORD_BYTES = _io.RECORD_BYTES
RawFormatError = _io.RawFormatError
RawPackReader = _io.RawPackReader
finite_displacement_mask = _io.finite_displacement_mask
frame_number = _io.frame_number
iter_frames = _io.iter_frames
valid_mask = _io.valid_mask
read_csv_frame = _io.read_csv_frame
read_csv_frame_data = _io.read_csv_frame_data
read_manifest = _io.read_manifest
raw_pack_commit_status = _io.raw_pack_commit_status
read_raw_frame = _io.read_raw_frame
read_raw_pack_header = _io.read_raw_pack_header
run_status = _io.run_status

__all__ = [
    "CSV_FIELD_ORDER",
    "CSV_RECORD_DTYPE",
    "CsvFormatError",
    "RAW_DTYPE",
    "RAW_FORMAT",
    "RAW_PACK_FILE_NAME",
    "RAW_PACK_FORMAT",
    "RAW_PACK_FRAME_DTYPE",
    "RAW_PACK_FRAME_SECOND52_DTYPE",
    "RAW_PACK_FRAME_UNCERT44_DTYPE",
    "RAW_PACK_SCHEMAS",
    "RAW_PACK_SCHEMA_FIRST28",
    "RAW_PACK_SCHEMA_FIRST_UNCERT44",
    "RAW_PACK_SCHEMA_SECOND52",
    "RAW_PACK_GRID_DTYPE",
    "RAW_PACK_HEADER_BYTES",
    "RAW_PACK_MAGIC",
    "RAW_PACK_MANIFEST_NAME",
    "RAW_PACK_RECORD_BYTES",
    "RECORD_BYTES",
    "RawFormatError",
    "RawPackReader",
    "finite_displacement_mask",
    "frame_number",
    "iter_frames",
    "valid_mask",
    "read_csv_frame",
    "read_csv_frame_data",
    "read_manifest",
    "raw_pack_commit_status",
    "read_raw_frame",
    "read_raw_pack_header",
    "run_status",
]
