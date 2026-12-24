#!/usr/bin/env python3
# Copyright (c) 2026 Chonglang Wang
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Byte parity of the CLI's two sequence loops (code-review-2026-12-22, item 0).

A CUDA build solves a first-order raw/raw-pack sequence in the device-resident
loop (src/device_sequence_loop.cu). CSV output, --diagnostics, --fftcc cpu and
--dual-gpu take the host loop (processFrame() in the CLI). The seeding, the two
fallbacks, the back-off and the merges are written twice, so the same command
could give different bytes depending on the output format.
OPENCORR_DISABLE_DEVICE_SEQUENCE_LOOP=1 forces raw-pack output through the host
loop, which makes the two comparable byte for byte.

Synthetic sequences, standard-library Python only (320x240 px, radius 7, grid 2,
small rigid drift, sensor noise on every frame):

steady            nothing fails, no fallback
local_jump        a 24x24 px block jumps by 4 px: POI-level fallback
global_jump       the left half jumps by 4 px: whole-frame fallback
persistent        a blacked-out block fails for 50 frames (zncc = -5), with
                  restored frames in between on which no POI is a candidate
flicker           two blocks. One alternates between black (always a candidate),
                  decorrelated texture (0 <= zncc < 0.8, a candidate only right
                  after a good frame) and restored; the other fails almost always,
                  so the first one's non-candidate frames still have candidates
persistent_edges  persistent without the mask, so POIs whose subset is partly
                  inside the block take part, with whatever zncc they get

persistent and flicker mask out the POIs whose subset is partly inside a block.
The class of every other POI (good, low, failed) is then known per frame, and so
is the number of POIs --poi-fallback-backoff submits: expected_submissions()
replays the device loop's rules in Python. A few POIs on decorrelated texture may
still land in another class; their number is the tolerance of that comparison.

Checks, for each scenario with default flags, --uncertainty,
--poi-fallback-backoff and --interp quintic:

1. the scenario really triggers what it is named after (read from the default run);
2. CUDA builds: the payload bytes and the per-frame QA record of the two loops
   are equal, and stderr shows that each run took the loop it was meant to take;
3. --uncertainty: the four uncertainty columns are finite where zncc is finite
   and >= 0, and NaN elsewhere;
4. persistent and flicker with --poi-fallback-backoff: the POI fallback count of
   every frame is the one the device rules give, in each loop.

A CPU-only build has the host loop only: check 1, and check 4 against the host
loop. --dual-gpu (needs two free devices, not part of ctest) also runs
--dual-gpu --uncertainty and compares it with the single-device host loop.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import random
import struct
import subprocess
import tempfile
from pathlib import Path

from run_frame_fallback_gate import make_speckles, quantize, render, write_pgm

WIDTH, HEIGHT = 320, 240
RADIUS, GRID = 7, 2
SIGMA, DENSITY, NOISE = 1.6, 0.08, 1.0
SEED = 20261222
GOOD_ZNCC = 0.8
FAILED_ZNCC = (-4.0, -5.0)  # always a fallback candidate
REACH = 4.0 * SIGMA + 7.0
JUMP_PX = 4.0
LOW_NOISE = 0.9            # white noise on a decorrelated block, in units of its contrast
LOW_SEED = 6               # a draw with which every POI on that block converges (zncc 0.48-0.72)
MAX_ITER = 40              # enough for every textured POI, so -4 does not add candidates of its own
RING = RADIUS + 4          # a POI this far outside a block does not see it
CORE = RADIUS + 9          # a POI this far inside sees nothing else, even with a deformed subset
DRIFT = [(0.30, -0.20), (0.40, -0.25), (0.50, -0.30), (0.60, -0.35)]
BLANK = 0                  # black: interpolating exact zeros leaves no rounding noise to correlate
LOOP_ENV = "OPENCORR_DISABLE_DEVICE_SEQUENCE_LOOP"
DEVICE_LOOP_LINE = "Device-resident multi-frame loop: enabled"

MODES = {
    "default": [],
    "uncertainty": ["--uncertainty"],
    "backoff": ["--poi-fallback-backoff"],
    "quintic": ["--interp", "quintic"],
}

# One letter per frame: G restored (good), C blacked out (failed), N decorrelated (low).
PERSISTENT = "G" + "C" * 12 + "G" + "C" * 9 + "GG" + "C" * 25 + "G" + "C" * 4
FLICKER_A = "G" + "CCC" + "NN" + "CCCCC" + "N" + "CCC" + "G" + "NN" + "CC" + "NNN" + "CCCCCC" + "G" + "NC" * 5 + "CCCC"
FLICKER_B = "G" + "C" * 17 + "G" + "C" * (len(FLICKER_A) - 19)
BLOCK_A = (50, 60, 42)      # x, y, side
BLOCK_B = (200, 130, 42)
EDGE_BLOCK = (148, 108, 24)

SCENARIOS = {
    "steady": {"frames": 6},
    "local_jump": {"frames": 8, "jump": (148, 108, 24, 24), "jump_from": 3},
    "global_jump": {"frames": 8, "jump": (0, 0, WIDTH // 2, HEIGHT), "jump_from": 3},
    "persistent": {"blocks": [(BLOCK_A, PERSISTENT)], "mask": True},
    "flicker": {"blocks": [(BLOCK_A, FLICKER_A), (BLOCK_B, FLICKER_B)], "mask": True},
    "persistent_edges": {"blocks": [(EDGE_BLOCK, PERSISTENT)], "mask": False},
}


# ---------------------------------------------------------------- sequences

class Scene:
    """Speckle images at a few exact displacements, rendered once and reused."""

    def __init__(self, jump_px: float = JUMP_PX) -> None:
        bounds = (-REACH, WIDTH + REACH, -REACH, HEIGHT + REACH)
        speckles = make_speckles(SEED, *bounds, DENSITY)
        self.reference = render(WIDTH, HEIGHT, speckles, 0.0, 0.0, SIGMA)
        self.mean = sum(self.reference) / len(self.reference)
        self.std = math.sqrt(sum((v - self.mean) ** 2 for v in self.reference)
                             / len(self.reference))
        self.drifted = [render(WIDTH, HEIGHT, speckles, u, v, SIGMA) for u, v in DRIFT]
        self.jumped = [render(WIDTH, HEIGHT, speckles, u + jump_px, v, SIGMA) for u, v in DRIFT]
        rng = random.Random(LOW_SEED)
        self.static = [rng.gauss(0.0, LOW_NOISE) for _ in range(WIDTH * HEIGHT)]

    def decorrelate(self, image: list[float], block) -> None:
        """Replace a block by the Laplacian of its texture plus fixed noise.

        It still correlates best at the true displacement, so IC-GN converges there:
        a low zncc without a failure.
        """
        x0, y0, side = block
        indices = [y * WIDTH + x for y in range(y0, y0 + side) for x in range(x0, x0 + side)]
        sharp = [4.0 * image[i] - image[i - 1] - image[i + 1] - image[i - WIDTH] - image[i + WIDTH]
                 for i in indices]
        rms = math.sqrt(sum(v * v for v in sharp) / len(sharp))
        for i, value in zip(indices, sharp):
            image[i] = self.mean + 0.8 * self.std * (value / rms + self.static[i])

    def pixels(self, image: list[float], seed: int) -> bytearray:
        return quantize(image, self.mean, self.std, NOISE, random.Random(seed))


def drift_index(frame: int) -> int:
    """0 1 2 3 2 1 0 1 ...: neighbouring frames are 0.1 px apart."""
    phase = frame % 6
    return phase if phase < 4 else 6 - phase


def frame_count(spec: dict) -> int:
    return len(spec["blocks"][0][1]) if "blocks" in spec else spec["frames"]


def compose(scene: Scene, spec: dict, frame: int, seed: int) -> bytearray:
    index = drift_index(frame)
    image = list(scene.drifted[index])
    if "jump" in spec and frame >= spec["jump_from"]:
        x0, y0, width, height = spec["jump"]
        for y in range(y0, y0 + height):
            row = y * WIDTH
            image[row + x0:row + x0 + width] = scene.jumped[index][row + x0:row + x0 + width]
    blank_blocks = []
    for block, pattern in spec.get("blocks", []):
        if pattern[frame] == "N":
            scene.decorrelate(image, block)
        elif pattern[frame] == "C":
            blank_blocks.append(block)
    pixels = scene.pixels(image, seed)
    for x0, y0, side in blank_blocks:
        for y in range(y0, y0 + side):
            pixels[y * WIDTH + x0:y * WIDTH + x0 + side] = bytes([BLANK]) * side
    return pixels


def write_mask(path: Path, blocks) -> None:
    """Keep POIs that sit deep inside a block or clear of it; drop the ones in between."""
    mask = bytearray([255]) * (WIDTH * HEIGHT)
    for (x0, y0, side), _pattern in blocks:
        for y in range(max(0, y0 - RING), min(HEIGHT, y0 + side + RING)):
            for x in range(max(0, x0 - RING), min(WIDTH, x0 + side + RING)):
                if not is_inside(x, y, (x0, y0, side)):
                    mask[y * WIDTH + x] = 0
    write_pgm(path, WIDTH, HEIGHT, mask)


def is_inside(x: int, y: int, block) -> bool:
    x0, y0, side = block
    return x0 + CORE <= x < x0 + side - CORE and y0 + CORE <= y < y0 + side - CORE


def build_sequence(scene: Scene, name: str, root: Path) -> None:
    spec = SCENARIOS[name]
    root.mkdir(parents=True)
    write_pgm(root / "ref.pgm", WIDTH, HEIGHT, scene.pixels(scene.reference, SEED + 2))
    lines = []
    for frame in range(frame_count(spec)):
        target = root / f"tar_{frame:03d}.pgm"
        write_pgm(target, WIDTH, HEIGHT, compose(scene, spec, frame, SEED + 100 + frame))
        lines.append(f"{target} frame_{frame:06d}.csv\n")
    (root / "tar_list.txt").write_text("".join(lines), encoding="utf-8")
    if spec.get("mask"):
        write_mask(root / "mask.pgm", spec["blocks"])


# ---------------------------------------------------------------- back-off model

def expected_submissions(pattern: str) -> list[bool]:
    """Per frame, whether a POI of this class sequence goes to the POI-level fallback.

    The rules of scanAndCountFailedKernel and mergePoiFallbackDeviceKernel: a good
    frame clears both counters, whether or not another POI is a candidate on it;
    only a candidate uses up cool-down; from the third consecutive failed retry on
    the next retry comes 4, 8, then 16 candidate frames later.
    """
    submitted = [False]  # frame 0 is solved from scratch and has no POI fallback
    streak = cooldown = 0
    for previous, current in zip(pattern, pattern[1:]):
        retry = False
        if current == "G":
            streak = cooldown = 0
        elif current == "C" or previous == "G":
            if cooldown:
                cooldown -= 1
            else:
                retry = True
                streak += 1
                cooldown = 0 if streak < 3 else min(4 << (streak - 3), 16) - 1
        submitted.append(retry)
    return submitted


# ---------------------------------------------------------------- runs

class Run:
    """One CLI run: grid, per-frame payload bytes and per-frame QA records."""

    def __init__(self, out_dir: Path, log: str) -> None:
        self.log = log
        data = (out_dir / "frames.ocraw").read_bytes()
        (_version, _flags, self.record_bytes, frames, self.poi_count, _header,
         _schema) = struct.unpack_from("<7I", data, 4)
        grid_offset, data_offset, stride, frame_bytes = struct.unpack_from("<4Q", data, 32)
        grid = struct.unpack_from(f"<{2 * self.poi_count}i", data, grid_offset)
        self.grid = list(zip(grid[0::2], grid[1::2]))
        self.payloads = [data[data_offset + k * stride:data_offset + k * stride + frame_bytes]
                         for k in range(frames)]
        manifest = json.loads((out_dir / "manifest.opencorr-raw-pack.json").read_text())
        self.qa = [frame["qa"] for frame in manifest["frames"]]
        self.engine = manifest["engine"]

    def records(self, frame: int) -> list[tuple]:
        return list(struct.iter_unpack(f"<{self.record_bytes // 4}f", self.payloads[frame]))


def run_cli(args, scenario: str, root: Path, mode: str, loop: str) -> Run:
    out_dir = root / f"out-{mode}-{loop}"
    log = root / f"cli-{mode}-{loop}.log"
    command = [str(args.binary), "--multi-frame", "--ref", str(root / "ref.pgm"),
               "--tar-list", str(root / "tar_list.txt"), "--output-dir", str(out_dir),
               str(RADIUS), str(GRID), "--threads", str(args.threads),
               "--gpu-device", str(args.gpu_device), "--conv-threshold", "0.001",
               "--max-iter", str(MAX_ITER), "--skip-fftcc", "--poi-fallback", "--output-format", "raw-pack"]
    if mode == "dual_uncertainty":
        command += ["--dual-gpu", "--uncertainty"]
    else:
        command += MODES[mode]
    if SCENARIOS[scenario].get("mask"):
        command += ["--mask", str(root / "mask.pgm"), "--mask-policy", "center"]
    env = {key: value for key, value in os.environ.items() if key != LOOP_ENV}
    if loop == "host":
        env[LOOP_ENV] = "1"
    with (root / "commands.txt").open("a") as handle:
        handle.write(f"[{loop}] {' '.join(command)}\n")
    with log.open("w") as handle:
        rc = subprocess.run(command, stdout=handle, stderr=subprocess.STDOUT, env=env).returncode
    if rc != 0:
        raise SystemExit(f"FAIL: CLI exited {rc}; see {log}")
    return Run(out_dir, log.read_text(errors="replace"))


# ---------------------------------------------------------------- checks

def is_bad(zncc: float) -> bool:
    return zncc != -3.0 and (not math.isfinite(zncc) or zncc < GOOD_ZNCC)


def stray_pois(name: str, run: Run) -> tuple[int, int]:
    """(POIs inside the blocks, those of them outside the intended class on some frame)."""
    classes = {"G": lambda z: z >= GOOD_ZNCC, "C": lambda z: z in FAILED_ZNCC,
               "N": lambda z: 0.0 <= z < GOOD_ZNCC}
    members, strays = 0, set()
    for block, pattern in SCENARIOS[name]["blocks"]:
        inside = [i for i, (x, y) in enumerate(run.grid) if is_inside(x, y, block)]
        members += len(inside)
        for frame, state in enumerate(pattern):
            records = run.records(frame)
            strays.update(i for i in inside if not classes[state](records[i][6]))
    return members, len(strays)


def check_trigger(name: str, run: Run) -> list[str]:
    """The scenario does what its name says, read from a default-flags run."""
    spec = SCENARIOS[name]
    errors = []
    counts = [qa["poi_fallback_count"] for qa in run.qa]
    whole = [k for k, qa in enumerate(run.qa) if qa["fallback_used"]]
    if len(run.qa) != frame_count(spec):
        return [f"{len(run.qa)} frames in the manifest, expected {frame_count(spec)}"]
    if name == "steady":
        if any(counts) or whole:
            errors.append(f"void: fallback on a steady sequence, counts {counts}, whole-frame {whole}")
    elif name == "global_jump":
        if spec["jump_from"] not in whole:
            errors.append(f"void: no whole-frame fallback on frame {spec['jump_from']}, only {whole}")
    else:
        if whole:
            errors.append(f"void: whole-frame fallback on frames {whole}")
        if name == "local_jump" and not counts[spec["jump_from"]]:
            errors.append(f"void: no POI-level fallback on frame {spec['jump_from']}, counts {counts}")
    for block, pattern in spec.get("blocks", []):
        failed = sum(state == "C" for state in pattern)
        if name.startswith("persistent"):
            quiet = [k for k, state in enumerate(pattern) if state == "G" and k and counts[k] == 0]
            if failed < 40 or not quiet:
                errors.append(f"void: {failed} failed frames, candidate-free frames in between {quiet}")
    if spec.get("mask"):
        members, strays = stray_pois(name, run)
        if members < 16 * len(spec["blocks"]) or strays > members // 5:
            errors.append(f"void: {members} POIs inside the blocks, {strays} of them not in the intended class")
    return errors


def check_schedule(name: str, run: Run) -> list[str]:
    """--poi-fallback-backoff submits exactly the POIs the device rules select."""
    spec = SCENARIOS[name]
    members, strays = stray_pois(name, run)
    if strays > members // 5:
        return [f"void: {strays} of {members} POIs inside the blocks are not in the intended class"]
    expected = [0] * frame_count(spec)
    for block, pattern in spec["blocks"]:
        members = sum(is_inside(x, y, block) for x, y in run.grid)
        for frame, retry in enumerate(expected_submissions(pattern)):
            expected[frame] += members if retry else 0
    actual = [qa["poi_fallback_count"] for qa in run.qa]
    wrong = [k for k, (a, b) in enumerate(zip(actual, expected)) if abs(a - b) > strays]
    if not wrong:
        return []
    k = wrong[0]
    return [f"POIs submitted on {len(wrong)} of {len(expected)} frames differ from the back-off rules, "
            f"first on frame {k}: {actual[k]}, expected {expected[k]} +- {strays}; "
            f"total {sum(actual)}, expected {sum(expected)}"]


def check_uncertainty(run: Run) -> list[str]:
    for frame in range(len(run.payloads)):
        for index, record in enumerate(run.records(frame)):
            valid = math.isfinite(record[6]) and record[6] >= 0.0
            if any(math.isfinite(value) != valid for value in record[7:11]):
                return [f"frame {frame} POI {run.grid[index]}: zncc {record[6]}, "
                        f"uncertainties {record[7:11]}"]
    return []


def compare_runs(left: Run, right: Run, labels: tuple[str, str]) -> list[str]:
    errors = []
    if left.grid != right.grid or left.record_bytes != right.record_bytes:
        return ["the two runs have different grids or record layouts"]
    size = left.record_bytes
    different, first = 0, None
    for frame, (a, b) in enumerate(zip(left.payloads, right.payloads)):
        if a == b:
            continue
        pois = [k for k in range(left.poi_count) if a[k * size:(k + 1) * size] != b[k * size:(k + 1) * size]]
        solution = sum(a[k * size:k * size + 28] != b[k * size:k * size + 28] for k in pois)
        different += 1
        if first is None:
            k = pois[0]
            first = (f"first on frame {frame}: {len(pois)} POIs, {solution} of them in u..zncc; "
                     f"POI {left.grid[k]}: {labels[0]} {left.records(frame)[k]}, "
                     f"{labels[1]} {right.records(frame)[k]}")
    if different:
        errors.append(f"payload bytes differ on {different} of {len(left.payloads)} frames, {first}")
    for frame, (a, b) in enumerate(zip(left.qa, right.qa)):
        if a != b:
            fields = {key: (a.get(key), b.get(key)) for key in sorted(set(a) | set(b)) if a.get(key) != b.get(key)}
            errors.append(f"QA differs, first on frame {frame}: {labels[0]}/{labels[1]} {fields}")
            break
    return errors


def drop_containers(root: Path) -> None:
    """After a pass: up to 600 MB of frames, which the inputs and commands left here make again."""
    for pack in root.glob("*/out-*/frames.ocraw"):
        pack.unlink()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--binary", required=True, type=Path,
                        help="opencorr_cli_cuda_mvp from any preset (CUDA or CPU-only)")
    parser.add_argument("--backend", required=True, choices=["cuda", "cpu"],
                        help="cuda: compare the two loops; cpu: the host loop against the back-off rules")
    parser.add_argument("--gpu-device", type=int, default=0)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--jobs", type=int, default=4, help="CLI runs at a time")
    parser.add_argument("--scenario", action="append", choices=sorted(SCENARIOS))
    parser.add_argument("--mode", action="append", choices=sorted(MODES))
    parser.add_argument("--dual-gpu", action="store_true",
                        help="also compare --dual-gpu --uncertainty with one device (uses devices 0 and 1)")
    parser.add_argument("--work-dir", type=Path,
                        help="evidence directory (must not exist); keeps the frames.ocraw files after a pass too")
    args = parser.parse_args()

    if args.work_dir:
        root = args.work_dir.resolve()  # the target list names absolute paths
        root.mkdir(parents=True, exist_ok=False)
    else:
        root = Path(tempfile.mkdtemp(prefix="opencorr-sequence-loop-parity-"))
    print("evidence:", root, flush=True)

    names = args.scenario or list(SCENARIOS)
    modes = args.mode or list(MODES)
    loops = ["host"]
    if args.backend == "cuda":
        loops.append("device")
    else:
        modes = [mode for mode in modes if mode not in ("uncertainty", "quintic")]  # need a CUDA build
    wanted = {(name, mode, loop) for name in names for mode in modes for loop in loops}
    wanted |= {(name, "default", "host") for name in names}  # the trigger checks read this run
    if args.dual_gpu:
        wanted |= {(name, mode, "host") for name in names for mode in ("uncertainty", "dual_uncertainty")}

    scene = Scene()
    for name in names:
        build_sequence(scene, name, root / name)
    runs: dict[tuple[str, str, str], Run] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
        pending = {key: pool.submit(run_cli, args, key[0], root / key[0], key[1], key[2])
                   for key in sorted(wanted)}
        for key, future in pending.items():
            runs[key] = future.result()

    results: list[dict] = []

    def report(scenario: str, mode: str, check: str, errors: list[str]) -> None:
        results.append({"scenario": scenario, "mode": mode, "check": check, "errors": errors})
        print(f"{'FAIL' if errors else 'PASS'} {scenario:<16} {mode:<16} {check}", flush=True)
        for message in errors:
            print(f"     {message}", flush=True)

    for name in names:
        report(name, "default", "scenario triggers", check_trigger(name, runs[name, "default", "host"]))
        for mode in modes:
            for loop in loops:
                run = runs[name, mode, loop]
                if (DEVICE_LOOP_LINE in run.log) != (loop == "device"):
                    report(name, mode, f"{loop} loop", [f"the run did not take the {loop} loop"])
                if mode == "uncertainty":
                    report(name, mode, f"{loop} loop: sigma finite exactly where zncc is valid",
                           check_uncertainty(run))
                if mode == "backoff" and SCENARIOS[name].get("mask"):
                    report(name, mode, f"{loop} loop: submissions follow the back-off rules",
                           check_schedule(name, run))
            if args.backend == "cuda":
                report(name, mode, "device loop == host loop",
                       compare_runs(runs[name, mode, "device"], runs[name, mode, "host"],
                                    ("device", "host")))
        if args.dual_gpu:
            report(name, "dual_uncertainty", "--dual-gpu == one device",
                   compare_runs(runs[name, "dual_uncertainty", "host"], runs[name, "uncertainty", "host"],
                                ("dual", "single")))

    engine = next(iter(runs.values())).engine
    failed = [f"{r['scenario']}/{r['mode']}: {r['check']}" for r in results if r["errors"]]
    print(f"binary: {args.binary} git_hash={engine.get('git_hash')} "
          f"icgn_backend={engine.get('icgn_backend')} fftcc_backend={engine.get('fftcc_backend')}")
    if engine.get("icgn_backend") != args.backend:
        failed.append(f"the binary's ICGN backend is {engine.get('icgn_backend')}, not {args.backend}")
    (root / "summary.json").write_text(json.dumps(
        {"binary": str(args.binary), "engine": engine, "results": results, "pass": not failed}, indent=1) + "\n")
    if failed:
        print(f"SEQUENCE LOOP PARITY FAIL ({len(failed)} of {len(results)} checks): " + "; ".join(failed))
        return 1
    if not args.work_dir:
        drop_containers(root)
    print(f"SEQUENCE LOOP PARITY PASS ({len(results)} checks)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
