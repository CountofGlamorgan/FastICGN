# Copyright (c) 2026 Chonglang Wang
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""FastICGN 2.0 Python package: zero-copy streaming DIC, ``.ocraw`` I/O,
full-field summaries, and analytic profile/transect extraction."""

from ._capi import (
    FASTICGN_DTYPE_FLOAT32,
    FASTICGN_DTYPE_UINT8,
    FASTICGN_DTYPE_UINT16,
    FASTICGN_FALLBACK_ALWAYS,
    FASTICGN_FALLBACK_BACKOFF,
    FASTICGN_FALLBACK_NONE,
    FASTICGN_INTERP_AUTO,
    FASTICGN_INTERP_LUT,
    FASTICGN_INTERP_ONTHEFLY,
    FASTICGN_INTERP_QUINTIC,
    FASTICGN_SCHEMA_FIRST28,
    FASTICGN_SCHEMA_FIRST_UNCERT44,
    FASTICGN_SCHEMA_SECOND52,
    FastIcgnError,
    find_capi_library,
    load_capi,
)
from .fullfield import summarize_fullfield_run
from .io import RawPackReader, read_raw_pack_header
from .streaming import DeviceArrayView, ReferenceState, SequenceRunner, StepOutput, parse_subset_radii
from .transect import extract_profile, propagate_cod_uncertainty

__all__ = [
    "DeviceArrayView",
    "FASTICGN_DTYPE_FLOAT32",
    "FASTICGN_DTYPE_UINT8",
    "FASTICGN_DTYPE_UINT16",
    "FASTICGN_FALLBACK_ALWAYS",
    "FASTICGN_FALLBACK_BACKOFF",
    "FASTICGN_FALLBACK_NONE",
    "FASTICGN_INTERP_AUTO",
    "FASTICGN_INTERP_LUT",
    "FASTICGN_INTERP_ONTHEFLY",
    "FASTICGN_INTERP_QUINTIC",
    "FASTICGN_SCHEMA_FIRST28",
    "FASTICGN_SCHEMA_FIRST_UNCERT44",
    "FASTICGN_SCHEMA_SECOND52",
    "FastIcgnError",
    "RawPackReader",
    "ReferenceState",
    "SequenceRunner",
    "StepOutput",
    "extract_profile",
    "find_capi_library",
    "load_capi",
    "parse_subset_radii",
    "propagate_cod_uncertainty",
    "read_raw_pack_header",
    "summarize_fullfield_run",
]
