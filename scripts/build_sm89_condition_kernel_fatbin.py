#!/usr/bin/env python3
"""Build the opt-in Ada condition kernel without rebuilding the SM90+ images."""

from pathlib import Path

from _fatbin_common import build_fatbin_header


ROOT = Path(__file__).resolve().parent.parent

if __name__ == "__main__":
    build_fatbin_header(
        script_name=Path(__file__).name,
        src=ROOT / "quadrants/runtime/cuda/graph_do_while_cond.cu",
        out_header=ROOT / "quadrants/runtime/cuda/graph_do_while_cond_sm89_fatbin.h",
        sm_versions=[89],
        base_name="kConditionKernelSm89Fatbin",
    )
