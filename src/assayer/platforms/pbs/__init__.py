"""PBS / Torque 平台适配器（P5-02）。"""

from __future__ import annotations

from assayer.platforms.pbs.adapter import (
    SUBMIT_SCRIPT_NAME,
    SUBMIT_TEMPLATE,
    PbsAdapter,
    job_details_from_record,
    parse_qstat_records,
    pbs_state_from_record,
)

__all__ = [
    "SUBMIT_SCRIPT_NAME",
    "SUBMIT_TEMPLATE",
    "PbsAdapter",
    "job_details_from_record",
    "parse_qstat_records",
    "pbs_state_from_record",
]
