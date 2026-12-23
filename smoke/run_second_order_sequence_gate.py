#!/usr/bin/env python3
# Copyright (c) 2026 Chonglang Wang
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Seeding and fallback of --shape-order 2 sequences (code-review-2026-12-22 R05).

A second-order frame used to start every POI from the previous frame's
deformation, valid or not, and never fell back to FFTCC: a region lost once
stayed lost. Now only good POIs (finite zncc >= 0.8) pass their deformation on,
the others start from FFTCC, and a frame whose bad ratio exceeds the baseline by
more than 0.03 is redone from FFTCC and merged POI by POI. There is no POI-level
retry within a frame.

Same synthetic scenes as run_sequence_loop_parity.py, with exact truth. The gate
runs against whichever backend the binary was built with:

steady       every POI stays good, no fallback
blackout     a 32x32 px block is black for three frames, then comes back: its POIs
             are good again on the first restored frame
block_jump   a 32x32 px block jumps by 6 px: lost on that frame, below the frame
             threshold, good at the true displacement on the next one
frame_jump   the whole image jumps by 6 px: the whole-frame fallback recovers it on
             the same frame, and the manifest says so

It also checks that the manifest does not claim a POI-level fallback, that
--temporal-extrapolation and --poi-fallback-backoff warn and do not change a
byte, and that a first-order run still records what it uses.

--reference-binary B compares payload bytes with another build of the same
backend in the two cases that must not change: the steady sequence and
--no-skip-fftcc.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import struct
import subprocess
import tempfile
from pathlib import Path

import run_sequence_loop_parity as scenes
from run_sequence_loop_parity import DRIFT, GOOD_ZNCC, Scene, drift_index

RADIUS, GRID = 10, 2
JUMP_PX = 6.0               # out of reach of IC-GN from the old position, within reach of FFTCC
MAX_ITER = 40
MAX_ERROR_PX = 0.15
BLOCK = (144, 104, 32)      # x, y, side
ZNCC = 12  # u ux uy uxx uxy uyy v vx vy vxx vxy vyy zncc
JUMP_FRAME = 3

scenes.SCENARIOS["blackout"] = {"blocks": [(BLOCK, "GCCCGGG")]}
scenes.SCENARIOS["block_jump"] = {"frames": 7, "jump": (*BLOCK, BLOCK[2]), "jump_from": JUMP_FRAME}
scenes.SCENARIOS["frame_jump"] = {"frames": 7, "jump": (0, 0, scenes.WIDTH, scenes.HEIGHT),
                                  "jump_from": JUMP_FRAME}
SCENARIOS = ["steady", "blackout", "block_jump", "frame_jump"]
UNUSED_FLAGS = ["--temporal-extrapolation", "--poi-fallback-backoff"]


class Run:
    def __init__(self, out_dir: Path, log: str) -> None:
        self.log = log
        data = (out_dir / "frames.ocraw").read_bytes()
        self.record_bytes, frames, count = struct.unpack_from("<3I", data, 12)
        grid_offset, data_offset, stride, frame_bytes = struct.unpack_from("<4Q", data, 32)
        grid = struct.unpack_from(f"<{2 * count}i", data, grid_offset)
        self.grid = list(zip(grid[0::2], grid[1::2]))
        self.payloads = [data[data_offset + k * stride:data_offset + k * stride + frame_bytes]
                         for k in range(frames)]
        manifest = json.loads((out_dir / "manifest.opencorr-raw-pack.json").read_text())
        self.qa = [frame["qa"] for frame in manifest["frames"]]
        self.engine = manifest["engine"]

    def records(self, frame: int) -> list[tuple]:
        return list(struct.iter_unpack(f"<{self.record_bytes // 4}f", self.payloads[frame]))


def run_cli(args, binary: Path, root: Path, tag: str, *extra: str, order: int = 2) -> Run:
    out_dir = root / f"out-{tag}"
    command = [str(binary), "--multi-frame", "--ref", str(root / "ref.pgm"),
               "--tar-list", str(root / "tar_list.txt"), "--output-dir", str(out_dir),
               str(RADIUS), str(GRID), "--shape-order", str(order), "--threads", str(args.threads),
               "--gpu-device", str(args.gpu_device), "--max-iter", str(MAX_ITER),
               "--output-format", "raw-pack", *extra]
    log = root / f"cli-{tag}.log"
    with log.open("w") as handle:
        handle.write(" ".join(command) + "\n")
        handle.flush()
        rc = subprocess.run(command, stdout=handle, stderr=subprocess.STDOUT).returncode
    if rc != 0:
        raise SystemExit(f"FAIL: CLI exited {rc}; see {log}")
    return Run(out_dir, log.read_text(errors="replace"))


def inside(grid, frame: int, jumped: bool, margin: int = RADIUS + 2) -> list[int]:
    """POIs whose target subset at the true displacement lies inside BLOCK."""
    u, v = DRIFT[drift_index(frame)]
    if jumped:
        u += JUMP_PX
    x0, y0, side = BLOCK
    return [i for i, (x, y) in enumerate(grid)
            if x0 + margin <= x + u <= x0 + side - 1 - margin
            and y0 + margin <= y + v <= y0 + side - 1 - margin]


def lost(run: Run, frame: int, pois: list[int], jumped: bool) -> list[int]:
    """The POIs that are not good, or good at a wrong displacement."""
    u, v = DRIFT[drift_index(frame)]
    if jumped:
        u += JUMP_PX
    records = run.records(frame)
    return [i for i in pois
            if not (records[i][ZNCC] >= GOOD_ZNCC and abs(records[i][0] - u) <= MAX_ERROR_PX
                    and abs(records[i][6] - v) <= MAX_ERROR_PX)]


def expect_recovered(run: Run, frame: int, pois: list[int], jumped: bool, allowed: float = 0.0) -> list[str]:
    missing = lost(run, frame, pois, jumped)
    if len(pois) >= 9 and len(missing) <= allowed * len(pois):
        return []
    example = f", for example {run.grid[missing[0]]}: {run.records(frame)[missing[0]]}" if missing else ""
    return [f"frame {frame}: {len(missing)} of {len(pois)} POIs not good at the true displacement{example}"]


def check_scenario(name: str, run: Run) -> list[str]:
    errors = []
    whole = [k for k, qa in enumerate(run.qa) if qa["fallback_used"]]
    bad = [sum(not record[ZNCC] >= GOOD_ZNCC for record in run.records(k)) for k in range(len(run.payloads))]
    if any(qa["poi_fallback_count"] for qa in run.qa):
        errors.append("a second-order frame reports a POI-level fallback")
    if name == "frame_jump":
        if whole != [JUMP_FRAME]:
            errors.append(f"whole-frame fallback on {whole}, expected [{JUMP_FRAME}]")
        qa = run.qa[JUMP_FRAME]
        if not qa["bad_ratio"] <= qa["fallback_threshold"]:
            errors.append(f"frame {JUMP_FRAME}: bad_ratio {qa['bad_ratio']} after the fallback, "
                          f"threshold {qa['fallback_threshold']}")
        if f"[FALLBACK] frame_{JUMP_FRAME:06d}.csv" not in run.log:
            errors.append(f"no [FALLBACK] line for frame {JUMP_FRAME}")
        in_image = [i for i, (x, _y) in enumerate(run.grid) if x + JUMP_PX + 1 < scenes.WIDTH - RADIUS - 3]
        errors += expect_recovered(run, JUMP_FRAME, in_image, True, 0.05)
    else:
        if whole:
            errors.append(f"void: whole-frame fallback on {whole}")
    if name == "steady" and any(bad):
        errors.append(f"bad POIs per frame {bad}")
    if name == "blackout":
        for frame in (4, 5, 6):
            errors += expect_recovered(run, frame, inside(run.grid, frame, False), False)
        if not all(bad[k] for k in (1, 2, 3)):
            errors.append(f"void: bad POIs per frame {bad}")
    if name == "block_jump":
        pois = inside(run.grid, JUMP_FRAME, True)
        if len(lost(run, JUMP_FRAME, pois, True)) < len(pois) // 2:
            errors.append(f"void: the jump on frame {JUMP_FRAME} did not lose the block")
        for frame in range(JUMP_FRAME + 1, len(run.payloads)):
            errors += expect_recovered(run, frame, inside(run.grid, frame, True), True)
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--binary", required=True, type=Path)
    parser.add_argument("--reference-binary", type=Path,
                        help="another build of the same backend; compares the cases that must not change")
    parser.add_argument("--gpu-device", type=int, default=0)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--jobs", type=int, default=4, help="CLI runs at a time")
    parser.add_argument("--work-dir", type=Path,
                        help="evidence directory (must not exist); keeps the frames.ocraw files after a pass too")
    args = parser.parse_args()
    if args.work_dir:
        root = args.work_dir.resolve()
        root.mkdir(parents=True, exist_ok=False)
    else:
        root = Path(tempfile.mkdtemp(prefix="opencorr-second-order-gate-"))
    print("evidence:", root, flush=True)

    scene = Scene(JUMP_PX)
    for name in SCENARIOS:
        scenes.build_sequence(scene, name, root / name)

    jobs = {(name, "new"): (args.binary, name, "new", ()) for name in SCENARIOS}
    jobs["blackout", "unused-flags"] = (args.binary, "blackout", "unused-flags", UNUSED_FLAGS)
    if args.reference_binary:
        jobs["steady", "reference"] = (args.reference_binary, "steady", "reference", ())
        for tag, binary in (("noskip-new", args.binary), ("noskip-reference", args.reference_binary)):
            jobs["block_jump", tag] = (binary, "block_jump", tag, ("--no-skip-fftcc",))
    runs = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
        pending = {key: pool.submit(run_cli, args, binary, root / name, tag, *extra)
                   for key, (binary, name, tag, extra) in jobs.items()}
        pending["steady", "order1"] = pool.submit(
            run_cli, args, args.binary, root / "steady", "order1", "--temporal-extrapolation", order=1)
        for key, future in pending.items():
            runs[key] = future.result()

    results = []

    def report(check: str, errors: list[str]) -> None:
        results.append({"check": check, "errors": errors})
        print(f"{'FAIL' if errors else 'PASS'} {check}", flush=True)
        for message in errors:
            print(f"     {message}", flush=True)

    for name in SCENARIOS:
        report(name, check_scenario(name, runs[name, "new"]))

    flagged, plain, first = runs["blackout", "unused-flags"], runs["blackout", "new"], runs["steady", "order1"]
    errors = [f"engine.{key} is {run.engine.get(key)} in a second-order manifest"
              for run in (flagged, plain) for key in ("poi_fallback", "temporal_extrapolation")
              if run.engine.get(key) is not False]
    if not (first.engine["poi_fallback"] is True and first.engine["temporal_extrapolation"] is True):
        errors.append(f"first-order manifest: {first.engine}")
    report("manifest records the policies in force", errors)
    errors = []
    warnings = [line for line in flagged.log.splitlines() if line.startswith("Warning:") and "no effect with --shape-order 2" in line]
    if len(warnings) != 1 or not all(flag in warnings[0] for flag in UNUSED_FLAGS):
        errors.append(f"warnings: {warnings}")
    if "no effect with --shape-order 2" in plain.log + first.log:
        errors.append("warning without the flags")
    if flagged.payloads != plain.payloads:
        errors.append("the flags changed the output")
    report("flags without a second-order meaning warn and change nothing", errors)
    if args.reference_binary:
        for check, left, right in (("steady", "new", "reference"),
                                   ("block_jump", "noskip-new", "noskip-reference")):
            a, b = runs[check, left], runs[check, right]
            different = [k for k, (x, y) in enumerate(zip(a.payloads, b.payloads)) if x != y]
            report(f"{check} {left} == {right}, byte for byte",
                   [f"frames {different}"] if different or len(a.payloads) != len(b.payloads) else [])

    engine = plain.engine
    failed = [r["check"] for r in results if r["errors"]]
    print(f"binary: {args.binary} git_hash={engine.get('git_hash')} icgn_backend={engine.get('icgn_backend')}")
    (root / "summary.json").write_text(json.dumps(
        {"binary": str(args.binary), "engine": engine, "results": results, "pass": not failed}, indent=1) + "\n")
    if not failed and not args.work_dir:
        scenes.drop_containers(root)
    print(f"SECOND-ORDER SEQUENCE GATE {'FAIL: ' + '; '.join(failed) if failed else 'PASS'} ({len(results)} checks)")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
