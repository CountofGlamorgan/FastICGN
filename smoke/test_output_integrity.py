#!/usr/bin/env python3
# Copyright (c) 2026 Chonglang Wang
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""End-to-end output integrity tests; all evidence is kept in a unique directory."""
import argparse
import errno
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile
import unittest

from generate_synthetic_dic import make_base, write_pgm

parser = argparse.ArgumentParser()
parser.add_argument('--binary', required=True, type=Path)
parser.add_argument('--fault-lib', type=Path)
parser.add_argument('--work-dir', type=Path)
args = parser.parse_args()
args.binary = args.binary.resolve()
if args.fault_lib: args.fault_lib = args.fault_lib.resolve()
ROOT = args.work_dir.resolve() if args.work_dir else Path(tempfile.mkdtemp(prefix='opencorr-output-integrity-'))
if args.work_dir: ROOT.mkdir(parents=True, exist_ok=False)
print('Evidence:', ROOT, flush=True)


def hashes(folder, suffix):
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(folder.glob('frame_*' + suffix))}


def snapshot(folder):
    return {str(p.relative_to(folder)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in folder.rglob('*') if p.is_file() and not p.name.startswith('.opencorr-tmp-')}


class OutputIntegrityTests(unittest.TestCase):
    def setUp(self):
        self.root = ROOT / self._testMethodName
        self.root.mkdir()
        self.inputs = self.root / '图像 inputs'
        self.inputs.mkdir()
        self.serial = 0
        width, height = 192, 128
        base = make_base(width, height, 20260916)
        write_pgm(self.inputs / 'ref.pgm', width, height, base)
        for i, shift in enumerate((.25, .65, 1.1, .4)):
            pixels = bytearray([127]) * (width * height)
            for y in range(height):
                for x in range(width):
                    sx = x - shift; ix = math.floor(sx); fraction = sx - ix
                    if 0 <= ix < width - 1:
                        pixels[y * width + x] = round((1 - fraction) * base[y * width + ix] + fraction * base[y * width + ix + 1])
            write_pgm(self.inputs / f'tar{i}.pgm', width, height, pixels)
        self.listing = self.root / 'targets.txt'
        self.set_targets(4)

    def set_targets(self, count, order=None):
        if order is None: order = range(count)
        self.listing.write_text(''.join(f'{self.inputs}/tar{i}.pgm frame_{j:06d}.csv\n' for j, i in enumerate(order)))

    def run_cli(self, out, fmt='raw', extra=(), fault=None, target='frame_000001.bin', success=True, cwd=None,
                durability=None, count=None, count_root=None, hold=None):
        command = [str(args.binary), '--multi-frame', '--ref', str(self.inputs / 'ref.pgm'),
                   '--tar-list', str(self.listing), '--output-dir', str(out), '7', '5',
                   '--threads', '2', '--gpu-device', '0', '--output-format', fmt] + list(extra)
        if durability: command += ['--durability', durability]
        env = dict(os.environ)
        if fault or count:
            if not args.fault_lib: self.skipTest('requires Linux syscall fault library')
            env['LD_PRELOAD'] = str(args.fault_lib)
        if fault: env.update(OPENCORR_TEST_IO_FAULT=fault, OPENCORR_TEST_IO_TARGET=target)
        if hold: env['OPENCORR_TEST_IO_HOLD'] = str(hold)
        if count:
            env['OPENCORR_TEST_IO_COUNT'] = str(count)
            if count_root: env['OPENCORR_TEST_IO_COUNT_ROOT'] = str(count_root)
        run = subprocess.run(command, env=env, cwd=cwd, capture_output=True, text=True,
                             errors='replace', timeout=120)
        self.serial += 1
        (self.root / f'run-{self.serial}.log').write_text(run.stdout + run.stderr)
        (self.root / f'run-{self.serial}.json').write_text(json.dumps({'command':command, 'fault':fault, 'target':target, 'rc':run.returncode}, indent=2)+'\n')
        if success: self.assertEqual(run.returncode, 0, run.stderr[-2500:])
        else: self.assertNotEqual(run.returncode, 0)
        return run

    def test_append_raw_in_frames_directory_preserves_prefix_and_history(self):
        out = self.root / 'frames'
        self.set_targets(2)
        self.run_cli('frames', cwd=self.root, extra=['--temporal-extrapolation'])
        old = {p.name:(p.stat().st_ino,p.stat().st_mtime_ns,p.read_bytes()) for p in out.glob('frame_*.bin')}
        manifest = out / 'manifest.opencorr-raw.json'
        manifest.write_text(json.dumps(json.loads(manifest.read_text()), ensure_ascii=True, indent=4))
        self.set_targets(4)
        self.run_cli('frames', cwd=self.root, extra=['--temporal-extrapolation'])
        fresh = self.root / 'fresh'
        self.run_cli(fresh, extra=['--temporal-extrapolation'])
        self.assertEqual(hashes(out,'.bin'), hashes(fresh,'.bin'))
        for name,(inode,mtime,data) in old.items():
            p=out/name; self.assertEqual((p.stat().st_ino,p.stat().st_mtime_ns,p.read_bytes()),(inode,mtime,data))
        before=snapshot(out)
        run=self.run_cli('frames', cwd=self.root, extra=['--temporal-extrapolation'])
        self.assertIn('Verified complete run',run.stderr)
        self.assertEqual(snapshot(out),before)

    def test_csv_resume_with_crop_and_diagnostics(self):
        extra=['--diagnostics','--output-roi','30,25,160,100','--output-step','2']
        out=self.root/'csv'
        self.set_targets(2); self.run_cli(out,'csv',extra)
        old=hashes(out,'.csv')
        self.set_targets(4); self.run_cli(out,'csv',extra)
        fresh=self.root/'fresh'; self.run_cli(fresh,'csv',extra)
        self.assertEqual(hashes(out,'.csv'),hashes(fresh,'.csv'))
        self.assertEqual(hashes(out/'diagnostics','.diagnostics.csv'),hashes(fresh/'diagnostics','.diagnostics.csv'))
        self.assertTrue(all(hashes(out,'.csv')[name]==value for name,value in old.items()))

    def test_zero_byte_untracked_output_is_rejected_and_preserved(self):
        out=self.root/'out';out.mkdir(); (out/'frame_000000.bin').write_bytes(b'')
        before=snapshot(out);self.run_cli(out,success=False)
        self.assertEqual(snapshot(out),before)

    def test_truncated_tracked_output_is_rejected_and_preserved(self):
        out=self.root/'out';self.run_cli(out)
        path=out/'frame_000001.bin';path.write_bytes(path.read_bytes()[:-1])
        before=snapshot(out);self.run_cli(out,success=False);self.assertEqual(snapshot(out),before)

    def test_same_length_corruption_is_rejected(self):
        out=self.root/'out';self.run_cli(out)
        path=out/'frame_000001.bin'; data=bytearray(path.read_bytes());data[100]^=1;path.write_bytes(data)
        before=snapshot(out);self.run_cli(out,success=False);self.assertEqual(snapshot(out),before)

    def test_changed_configuration_is_rejected(self):
        out=self.root/'out';self.run_cli(out)
        before=snapshot(out);self.run_cli(out,extra=['--max-iter','11'],success=False);self.assertEqual(snapshot(out),before)

    def test_changed_input_same_size_and_timestamp_is_rejected(self):
        out=self.root/'out';self.run_cli(out)
        path=self.inputs/'tar2.pgm';stat=path.stat();data=bytearray(path.read_bytes());data[-1]^=1;path.write_bytes(data)
        os.utime(path,ns=(stat.st_atime_ns,stat.st_mtime_ns))
        before=snapshot(out);self.run_cli(out,success=False);self.assertEqual(snapshot(out),before)

    def test_reordered_targets_are_rejected(self):
        out=self.root/'out';self.run_cli(out)
        before=snapshot(out);self.set_targets(4,[1,0,2,3]);self.run_cli(out,success=False);self.assertEqual(snapshot(out),before)

    def test_changed_version_record_is_rejected(self):
        out=self.root/'out';self.run_cli(out)
        path=out/'.opencorr-state/contract.json';j=json.loads(path.read_text());j['git_hash']='foreign';path.write_text(json.dumps(j))
        before=snapshot(out);self.run_cli(out,success=False);self.assertEqual(snapshot(out),before)

    def test_malformed_and_duplicate_json_are_rejected(self):
        for label,content in [('truncated','{"frames":['),('duplicate','{"format":"x","format":"y","frames":[]}')]:
            out=self.root/label;self.run_cli(out)
            (out/'manifest.opencorr-raw.json').write_text(content)
            before=snapshot(out);self.run_cli(out,success=False);self.assertEqual(snapshot(out),before)

    def test_semantically_changed_complete_manifest_is_rejected(self):
        out=self.root/'out';self.run_cli(out)
        path=out/'manifest.opencorr-raw.json';j=json.loads(path.read_text());j['frames']=[];path.write_text(json.dumps(j))
        before=snapshot(out);self.run_cli(out,success=False);self.assertEqual(snapshot(out),before)

    def test_missing_committed_file_is_recreated_by_replay(self):
        out=self.root/'out';self.run_cli(out);expected=hashes(out,'.bin')
        (out/'frame_000002.bin').unlink()
        self.run_cli(out);self.assertEqual(hashes(out,'.bin'),expected)

    def test_empty_filtered_raw_is_valid_only_with_intent(self):
        out=self.root/'out';extra=['--output-roi','500,500,600,600']
        self.run_cli(out,extra=extra)
        self.assertTrue(all(p.stat().st_size==0 for p in out.glob('frame_*.bin')))
        self.run_cli(out,extra=extra)

    def test_untracked_extra_frame_and_symlink_are_rejected(self):
        out=self.root/'out';self.run_cli(out)
        (out/'frame_999999.bin').write_bytes(b'foreign')
        before=snapshot(out);self.run_cli(out,success=False);self.assertEqual(snapshot(out),before)
        (out/'frame_999999.bin').unlink()
        p=out/'frame_000001.bin';copy=self.root/'outside';copy.write_bytes(p.read_bytes());p.unlink();p.symlink_to(copy)
        before=copy.read_bytes();self.run_cli(out,success=False);self.assertEqual(copy.read_bytes(),before)

    def test_unsafe_and_duplicate_output_names_are_rejected(self):
        for label,names in [('escape',['../escape.bin','ok.bin']),('duplicate',['same.csv','same.bin']),('reserved',['.opencorr-state','ok.bin'])]:
            self.listing.write_text(''.join(f'{self.inputs}/tar{i}.pgm {name}\n' for i,name in enumerate(names)))
            self.run_cli(self.root/label,success=False)
        self.assertFalse((self.root/'escape.bin').exists())

    def test_output_directory_lock_prevents_concurrent_run(self):
        out=self.root/'out';out.mkdir()
        fd=os.open(out,os.O_RDONLY|os.O_DIRECTORY)
        try:
            fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
            self.run_cli(out,success=False)
            self.assertFalse((out/'.opencorr-state').exists())
        finally: os.close(fd)

    def test_crash_windows_resume_to_identical_bytes(self):
        fresh=self.root/'fresh';self.run_cli(fresh)
        for policy in ('rename','fsync'):
            for mode in ('crash-before-publish','crash-after-publish','publish-error'):
                out=self.root/f'{policy}-{mode}';run=self.run_cli(out,fault=mode,success=False,durability=policy)
                if mode.startswith('crash'):self.assertEqual(run.returncode,86)
                self.assertFalse((out/'.opencorr-state/complete.json').exists())
                prefix={p.name:(p.stat().st_ino,p.read_bytes()) for p in out.glob('frame_*.bin')}
                self.assertTrue(all(len(d)==len(prefix[n][1]) for n,(_,d) in prefix.items()))
                self.run_cli(out,durability=policy)
                self.assertEqual(hashes(out,'.bin'),hashes(fresh,'.bin'))
                for name,(inode,data) in prefix.items(): self.assertEqual(((out/name).stat().st_ino,(out/name).read_bytes()),(inode,data))

    def verify_only(self, out):
        before = snapshot(out)
        run = subprocess.run([str(args.binary), '--verify-only', str(out)], capture_output=True, text=True, timeout=120)
        self.assertEqual(snapshot(out), before)
        return json.loads(run.stdout)

    def test_raw_pack_ledger_cut_off_inside_a_record(self):
        # code-review-2026-12-22: a run killed while it wrote a line of pack_commits.jsonl
        # could not be resumed, because half a line counted as a damaged ledger.
        fresh = self.root / 'fresh'
        self.run_cli(fresh, 'raw-pack')
        ledger = '.opencorr-state/pack_commits.jsonl'
        payload = (fresh / 'frames.ocraw').read_bytes()
        whole = (fresh / ledger).read_bytes()

        def resumes(out):
            run = self.run_cli(out, 'raw-pack')
            self.assertEqual((out / 'frames.ocraw').read_bytes(), payload)
            lines = (out / ledger).read_bytes().split(b'\n')
            self.assertEqual(lines.pop(), b'')
            self.assertEqual(sorted(json.loads(line)['frame_index'] for line in lines), [0, 1, 2, 3])
            self.assertEqual(self.verify_only(out)['status'], 'complete')
            return run.stderr

        # A real kill, under both durability policies.
        for policy in ('rename', 'fsync'):
            out = self.root / f'killed-{policy}'
            run = self.run_cli(out, 'raw-pack', fault='crash-mid-ledger', target='frame_000002', success=False,
                               durability=policy)
            self.assertEqual(run.returncode, 86)
            self.assertFalse((out / ledger).read_bytes().endswith((b'}', b'}\n')))
            report = self.verify_only(out)
            self.assertEqual(report['status'], 'incomplete', report)
            self.assertIn('frames.ocraw#2', report['missing'])
            self.assertTrue(any('unfinished record' in text for text in report['warnings']), report['warnings'])
            self.assertIn('Cut an unfinished record', resumes(out))

        # Every way a write can stop, on a run that never reached its completion record.
        records = whole.splitlines(keepends=True)
        self.assertEqual(len(records), 4)
        def stopped(label, ledger_bytes):
            out = self.root / label
            shutil.copytree(fresh, out)
            for name in ('.opencorr-state/complete.json', 'manifest.opencorr-raw-pack.json'): (out / name).unlink()
            (out / ledger).write_bytes(ledger_bytes)
            return out
        two = b''.join(records[:2])
        for label, tail, frames in (('one-byte', records[2][:1], 2), ('half', records[2][:len(records[2]) // 2], 2),
                                    ('no-brace', records[2][:-2], 2), ('zeros', b'\0' * 64, 2),
                                    ('no-newline', records[2][:-1], 3)):
            with self.subTest(tail=label):
                out = stopped(label, two + tail)
                report = self.verify_only(out)
                self.assertEqual((report['status'], report['frames_verified']), ('incomplete', frames), report)
                self.assertEqual('Cut an unfinished record' in resumes(out), label != 'no-newline')
        with self.subTest(tail='first-record'):
            resumes(stopped('first-record', records[0][:50]))

        # Anything else that is not a record is still damage, and is left alone.
        for label, content in (('ends-in-newline', two + b'{"frame_index"\n'),
                               ('in-the-middle', records[0] + b'{"frame_index"\n' + records[2]),
                               ('json-but-no-record', two + b'{"schema_version":2}')):
            with self.subTest(damage=label):
                out = stopped(label, content)
                self.assertEqual(self.verify_only(out)['status'], 'damaged')
                before = snapshot(out)
                self.assertIn('resume refused', self.run_cli(out, 'raw-pack', success=False).stderr)
                self.assertEqual(snapshot(out), before)

    def test_raw_pack_append_that_stops_leaves_a_usable_run(self):
        # code-review-2026-12-22 R11: an append rewrote the container's header when it started.
        # If it then failed, the finished shorter run was "damaged" and its command refused.
        pack, ledger = 'frames.ocraw', '.opencorr-state/pack_commits.jsonl'
        small = self.inputs / 'small.pgm'
        write_pgm(small, 96, 64, bytes(96 * 64))
        orders = {'two': [0, 1], 'three': [0, 1, 2], 'four': [0, 1, 2, 3], 'other': [0, 1, 3]}
        for diagnostics in ((), ('--diagnostics',)):
            prefix = 'diag-' if diagnostics else ''
            fresh = {}
            for name, order in orders.items():
                self.set_targets(len(order), order)
                self.run_cli(self.root / (prefix + name), 'raw-pack', diagnostics)
                fresh[name] = (self.root / (prefix + name) / pack).read_bytes()
            offset, stride = struct.unpack_from('<QQ', fresh['two'], 40)
            third = str(offset + 2 * stride)
            # In the order of the writes. Up to the replacement of contract.json the shorter list
            # is the recorded one, whatever the append left; the header follows the contract.
            stops = (('unusable-image', None, small.name), ('before-frame', 'crash-before-pwrite', third),
                     ('after-frame', 'crash-after-pwrite', third), ('inside-commit', 'crash-mid-ledger', 'frame_000002'),
                     ('full-disk', 'ledger-error', None), ('after-commit', 'crash-before-rename', 'contract.json'),
                     ('after-contract', 'crash-after-rename', 'contract.json'),
                     ('before-header', 'crash-before-pwrite', '0'), ('after-header', 'crash-after-pwrite', '0'))
            if diagnostics:
                stops = (('after-intent', 'crash-before-publish', 'frame_000002.diagnostics.csv'),
                         ('after-diagnostics', 'crash-after-publish', 'frame_000002.diagnostics.csv'))
            for label, fault, target in stops:
                for policy in ('rename',) if diagnostics else ('rename', 'fsync'):
                    with self.subTest(stop=label, durability=policy):
                        out = self.root / f'{policy}-{label}'
                        shutil.copytree(self.root / (prefix + 'two'), out)
                        longer = 'four' if label == 'full-disk' else 'three' # a second frame waits behind the error
                        self.set_targets(len(orders[longer]))
                        if fault is None:
                            self.listing.write_text(self.listing.read_text().replace('tar2.pgm', target))
                        run = self.run_cli(out, 'raw-pack', diagnostics, fault=fault, target=target or '', success=False,
                                           durability=policy, hold=third if diagnostics else None)
                        self.assertEqual(run.returncode, 86 if fault and fault.startswith('crash') else 1)
                        recorded = 3 if label in ('after-contract', 'before-header', 'after-header') else 2
                        self.assertEqual(len(json.loads((out / '.opencorr-state/contract.json').read_text())['targets']), recorded)
                        report = self.verify_only(out)
                        self.assertEqual((report['status'], report['frames_verified'], report['mismatched_count']),
                                         ('incomplete' if recorded == 3 else 'complete', recorded, 0), report)

                        def rerun(name, expected):
                            copy = self.root / f'{policy}-{label}-{name}'
                            if not copy.exists(): shutil.copytree(out, copy)
                            if name == 'moved': (copy / pack).unlink()
                            self.set_targets(len(orders[expected]), orders[expected])
                            run = self.run_cli(copy, 'raw-pack', diagnostics, durability=policy)
                            self.assertEqual((copy / pack).read_bytes(), fresh[expected])
                            self.assertEqual((copy / ledger).read_bytes().count(b'frame_index'), len(orders[expected]))
                            report = self.verify_only(copy)
                            self.assertEqual((report['status'], report['warnings']), ('complete', []), report)
                            return run

                        def refuse(name, place, damage):
                            # A file that the append did not write there is somebody else's.
                            copy = self.root / f'{policy}-{label}-{name}'
                            if not copy.exists(): shutil.copytree(out, copy)
                            damage(copy)
                            before = snapshot(copy)
                            if place == 'diagnostics': self.assertEqual(self.verify_only(copy)['status'], 'damaged')
                            for order in (orders['two'], orders['three'], orders['other']):
                                self.set_targets(len(order), order)
                                refused = self.run_cli(copy, 'raw-pack', diagnostics, success=False)
                                self.assertIn('untracked entry', refused.stderr)
                            self.assertEqual(snapshot(copy), before)
                            return copy
                        if recorded == 2:
                            self.assertIn('Verified complete run', rerun('short', 'two').stderr)
                            # Another image may take the place of the one that failed.
                            rerun('other', 'other')
                            if label == 'after-commit': rerun('moved', 'other') # without the container
                            if diagnostics:
                                place = Path('diagnostics') / target
                                mine = refuse('short', 'diagnostics', lambda run: (run / place).write_text('mine'))
                                (mine / place).unlink()
                                rerun('short', 'other')
                                refuse('elsewhere', 'root', lambda run: (run / target).write_text('mine'))
                            if label == 'after-diagnostics':
                                refuse('unexplained', 'diagnostics',
                                       lambda run: (run / '.opencorr-state/contract.pending.json').unlink())
                        rerun('same', longer)

    def test_raw_pack_header_out_of_step_with_the_contract(self):
        # The states a header can be in without being damaged: behind contract.json, or (left
        # by an older binary) ahead of it, at contract.pending.json.
        pack, contract = 'frames.ocraw', '.opencorr-state/contract.json'
        for count in (2, 4):
            self.set_targets(count); self.run_cli(self.root / f'fresh{count}', 'raw-pack')
        two, four = ((self.root / name / pack).read_bytes() for name in ('fresh2', 'fresh4'))

        ahead = self.root / 'ahead'
        shutil.copytree(self.root / 'fresh2', ahead)
        shutil.copy(self.root / 'fresh4' / contract, ahead / '.opencorr-state/contract.pending.json')
        (ahead / pack).write_bytes(four[:4096] + two[4096:] + bytes(len(four) - len(two)))
        report = self.verify_only(ahead)
        self.assertEqual((report['status'], report['frames_verified']), ('complete', 2), report)
        self.assertTrue(any('already describes the 4 targets' in text for text in report['warnings']), report)
        self.set_targets(2)
        self.assertIn('Verified complete run', self.run_cli(ahead, 'raw-pack').stderr)
        self.assertEqual((ahead / pack).read_bytes(), two)
        self.assertEqual(self.verify_only(ahead)['warnings'], [])

        behind = self.root / 'behind'
        shutil.copytree(self.root / 'fresh4', behind)
        (behind / pack).write_bytes(two[:4096] + four[4096:])
        report = self.verify_only(behind)
        self.assertEqual((report['status'], report['frames_verified']), ('incomplete', 4), report)
        self.assertTrue(any('first 2 of 4 recorded targets' in text for text in report['problems']), report)
        self.set_targets(4)
        self.assertIn('Verified complete run', self.run_cli(behind, 'raw-pack').stderr)
        self.assertEqual((behind / pack).read_bytes(), four)
        self.assertEqual(self.verify_only(behind)['status'], 'complete')

    def test_raw_pack_header_damage_gets_one_verdict(self):
        # code-review-2026-12-22 R13: a flipped bit in the header's contract digest was
        # "damaged" for --verify-only and "Verified complete run" for the run's own command.
        pack = 'frames.ocraw'
        two, four = self.root / 'two', self.root / 'four'
        self.set_targets(2); self.run_cli(two, 'raw-pack')
        self.set_targets(4); self.run_cli(four, 'raw-pack')
        whole = (four / pack).read_bytes()
        # First and last byte of every header field, as (offset, bits); 16 is the frame count.
        flips = [(offset, 1) for field in ((0, 4), (4, 4), (8, 4), (12, 4), (16, 4), (20, 4), (24, 4), (28, 4),
                                           (32, 8), (40, 8), (48, 8), (56, 8), (64, 16), (80, 16))
                 for offset in (field[0], sum(field) - 1)] + [(16, 4), (16, 6)]
        for offset, bits in flips:
            with self.subTest(offset=offset, bits=bits):
                data = bytearray(whole)
                data[offset] ^= bits
                (four / pack).write_bytes(data)
                self.assertEqual(self.verify_only(four)['status'], 'damaged')
                before = snapshot(four)
                self.assertIn('resume refused', self.run_cli(four, 'raw-pack', success=False).stderr)
                self.assertEqual(snapshot(four), before)
        self.run_cli(four, 'raw-pack', ['--repair'])
        self.assertEqual((four / pack).read_bytes(), whole)
        self.assertEqual(self.verify_only(four)['status'], 'complete')
        # The header of a longer list that no contract explains, and a damaged one that an
        # append meets.
        data = bytearray((two / pack).read_bytes())
        for label, content, count in (('unexplained', whole[:4096] + data[4096:] + bytes(len(whole) - len(data)), 2),
                                      ('append', data[:70] + bytes([data[70] ^ 1]) + data[71:], 4)):
            with self.subTest(header=label):
                (two / pack).write_bytes(content)
                self.assertEqual(self.verify_only(two)['status'], 'damaged')
                self.set_targets(count)
                before = snapshot(two)
                self.assertIn('resume refused', self.run_cli(two, 'raw-pack', success=False).stderr)
                self.assertEqual(snapshot(two), before)

    def test_short_write_sync_and_close_failure_never_publish_partial_file(self):
        for policy in ('rename','fsync'):
            for mode in ('short-write','close-error'):
                out=self.root/f'{policy}-{mode}';self.run_cli(out,fault=mode,success=False,durability=policy)
                self.assertFalse((out/'.opencorr-state/complete.json').exists())
                self.assertEqual(list(out.glob('frame_*.bin')),[])
                self.run_cli(out,durability=policy)
                self.assertEqual(len(list(out.glob('frame_*.bin'))),4)
        out=self.root/'fsync-error';self.run_cli(out,fault='fsync-error',success=False,durability='fsync')
        self.assertEqual(list(out.glob('frame_*.bin')),[])
        self.run_cli(out,durability='fsync');self.assertEqual(len(list(out.glob('frame_*.bin'))),4)
        # rename issues no payload fsync, so the same injection cannot fire at all
        clean=self.root/'fsync-error-rename';self.run_cli(clean,fault='fsync-error',durability='rename')
        self.assertEqual(hashes(clean,'.bin'),hashes(out,'.bin'))

    def sync_calls(self, label, targets, durability):
        report=self.root/f'fsync-{label}.txt';out=(self.root/label).resolve()
        self.set_targets(targets);self.run_cli(out,durability=durability,count=report,count_root=out)
        return sum(int(v) for v in report.read_text().split()),out

    def test_rename_policy_costs_no_fsync_per_frame(self):
        rename_2,_=self.sync_calls('rename2',2,'rename')
        rename_4,rename_dir=self.sync_calls('rename4',4,'rename')
        fsync_2,_=self.sync_calls('fsync2',2,'fsync')
        fsync_4,fsync_dir=self.sync_calls('fsync4',4,'fsync')
        (self.root/'fsync-counts.json').write_text(json.dumps(
            {'rename_2':rename_2,'rename_4':rename_4,'fsync_2':fsync_2,'fsync_4':fsync_4},indent=2)+'\n')
        self.assertEqual(rename_4-rename_2,0)          # zero fsync per published frame
        self.assertLess(rename_4,8)                    # only the constant completion barrier
        self.assertGreaterEqual(fsync_4-fsync_2,8)     # at least four fsync per published frame
        self.assertEqual(hashes(rename_dir,'.bin'),hashes(fsync_dir,'.bin'))

    def test_durability_choice_is_not_part_of_the_resume_contract(self):
        out=self.root/'out';self.set_targets(2);self.run_cli(out,durability='fsync')
        old=hashes(out,'.bin')
        self.set_targets(4);self.run_cli(out,durability='rename')
        fresh=self.root/'fresh';self.run_cli(fresh,durability='rename')
        self.assertEqual(hashes(out,'.bin'),hashes(fresh,'.bin'))
        self.assertTrue(all(hashes(out,'.bin')[name]==value for name,value in old.items()))
        run=self.run_cli(out,extra=['--durability','nope'],success=False)
        self.assertIn('--durability must be rename or fsync',run.stderr)

    def test_manifests_record_the_effective_durability(self):
        for policy in ('rename','fsync'):
            out=self.root/policy;self.run_cli(out,extra=['--diagnostics'],durability=policy)
            self.assertEqual(json.loads((out/'manifest.opencorr-raw.json').read_text())['durability'],policy)
            diagnostics=out/'diagnostics/manifest.opencorr-diagnostics.json'
            self.assertEqual(json.loads(diagnostics.read_text())['durability'],policy)
            self.assertEqual(json.loads((out/'.opencorr-state/complete.json').read_text())['durability'],policy)

    def test_repair_regenerates_only_the_damaged_frame(self):
        fresh=self.root/'fresh';self.run_cli(fresh)
        out=self.root/'out';self.run_cli(out);expected=hashes(out,'.bin')
        self.assertEqual(expected,hashes(fresh,'.bin'))
        keep={p.name:(p.stat().st_ino,p.stat().st_mtime_ns) for p in out.glob('frame_*.bin') if p.name!='frame_000002.bin'}
        broken=out/'frame_000002.bin';size=broken.stat().st_size;broken.write_bytes(broken.read_bytes()[:-4])
        run=self.run_cli(out,success=False);self.assertIn('--repair',run.stderr)
        run=self.run_cli(out,extra=['--repair']);self.assertIn('Repair: quarantined',run.stderr)
        self.assertEqual(hashes(out,'.bin'),expected)
        for name,(inode,mtime) in keep.items():
            p=out/name;self.assertEqual((p.stat().st_ino,p.stat().st_mtime_ns),(inode,mtime))
        moved=sorted((out/'.opencorr-state/quarantine').rglob('frame_000002.bin'))
        self.assertEqual(len(moved),1);self.assertEqual(moved[0].stat().st_size,size-4)
        before=snapshot(out);run=self.run_cli(out)
        self.assertIn('Verified complete run',run.stderr);self.assertEqual(snapshot(out),before)

    def test_repair_adopts_missing_intent_and_crash_temporaries(self):
        out=self.root/'out';self.run_cli(out);expected=hashes(out,'.bin')
        state=out/'.opencorr-state'
        intents=sorted(p for p in state.glob('*.json') if p.name not in ('contract.json','complete.json'))
        self.assertEqual(len(intents),4);intents[0].unlink()
        (out/'.opencorr-tmp-999999-7').write_bytes(b'crash residue')
        self.run_cli(out,success=False)
        self.run_cli(out,extra=['--repair'])
        self.assertEqual(hashes(out,'.bin'),expected)
        self.assertFalse((out/'.opencorr-tmp-999999-7').exists())
        self.assertEqual(len(list((state/'quarantine').rglob('.opencorr-tmp-999999-7'))),1)

    def test_repair_still_rejects_foreign_files_symlinks_and_changed_options(self):
        out=self.root/'out';self.run_cli(out)
        (out/'frame_999999.bin').write_bytes(b'foreign')
        before=snapshot(out);self.run_cli(out,extra=['--repair'],success=False);self.assertEqual(snapshot(out),before)
        (out/'frame_999999.bin').unlink()
        self.run_cli(out,extra=['--repair','--max-iter','11'],success=False)
        self.set_targets(4,[1,0,2,3]);self.run_cli(out,extra=['--repair'],success=False);self.set_targets(4)
        p=out/'frame_000001.bin';copy=self.root/'outside';copy.write_bytes(p.read_bytes());p.unlink();p.symlink_to(copy)
        kept=copy.read_bytes();self.run_cli(out,extra=['--repair'],success=False)
        self.assertEqual(copy.read_bytes(),kept)

    def test_failed_append_can_still_resume_the_original_target_list(self):
        out=self.root/'out';self.set_targets(2);self.run_cli(out);two=hashes(out,'.bin')
        self.set_targets(4)
        run=self.run_cli(out,fault='crash-before-publish',target='frame_000002.bin',success=False)
        self.assertEqual(run.returncode,86)
        self.assertTrue((out/'.opencorr-state/contract.pending.json').exists())
        self.assertEqual(hashes(out,'.bin'),two)
        self.set_targets(2);run=self.run_cli(out)
        self.assertIn('Verified complete run',run.stderr);self.assertEqual(hashes(out,'.bin'),two)
        self.set_targets(4);self.run_cli(out)
        self.assertFalse((out/'.opencorr-state/contract.pending.json').exists())
        fresh=self.root/'fresh';self.run_cli(fresh)
        self.assertEqual(hashes(out,'.bin'),hashes(fresh,'.bin'))

    def test_non_utf8_output_directory_fails_before_any_write(self):
        broken=self.root/os.fsdecode(b'out-\xff\xfe')
        run=self.run_cli(broken,success=False)
        self.assertIn('non-UTF-8',run.stderr)
        self.assertFalse(broken.exists())

    def test_failed_manifest_publication_preserves_previous_manifest(self):
        out=self.root/'out';self.set_targets(1);self.run_cli(out)
        manifest=out/'manifest.opencorr-raw.json';old=manifest.read_bytes()
        self.set_targets(4);self.run_cli(out,fault='metadata-error',target=manifest.name,success=False)
        self.assertEqual(manifest.read_bytes(),old)
        self.run_cli(out)
        self.assertEqual(len(json.loads(manifest.read_text())['frames']),4)

    def test_complete_resume_archives_crash_residue_and_pending_contract(self):
        out=self.root/'out';self.run_cli(out);before=hashes(out,'.bin')
        state=out/'.opencorr-state'
        (out/'.opencorr-tmp-12345-7').write_bytes(b'orphan payload')
        (state/'.opencorr-tmp-12345-8').write_bytes(b'orphan intent')
        (state/'contract.pending.json').write_text('{abandoned append')
        run=self.run_cli(out)
        self.assertIn('Verified complete run',run.stderr)
        self.assertEqual(hashes(out,'.bin'),before)
        for name in ('.opencorr-tmp-12345-7','.opencorr-tmp-12345-8','contract.pending.json'):
            self.assertFalse((out/name).exists());self.assertFalse((state/name).exists())
            self.assertEqual(len(list((state/'quarantine').rglob(name))),1)

    def test_repair_invalid_completion_preserves_verified_payloads(self):
        for label in ('syntax','schema'):
            out=self.root/label;self.run_cli(out);before=hashes(out,'.bin')
            stats={p.name:(p.stat().st_ino,p.stat().st_mtime_ns) for p in out.glob('frame_*.bin')}
            complete=out/'.opencorr-state/complete.json';complete.write_text('{truncated' if label=='syntax' else '{}')
            rejected=self.run_cli(out,success=False);self.assertIn('--repair',rejected.stderr)
            self.run_cli(out,extra=['--repair'])
            self.assertEqual(hashes(out,'.bin'),before)
            self.assertEqual(stats,{p.name:(p.stat().st_ino,p.stat().st_mtime_ns) for p in out.glob('frame_*.bin')})
            self.assertEqual(len(list((out/'.opencorr-state/quarantine').rglob('complete.json'))),1)
            self.run_cli(out)

    def test_resume_skips_reserved_names_that_are_not_regular_files(self):
        out=self.root/'out';self.set_targets(2);self.run_cli(out);two=hashes(out,'.bin')
        state=out/'.opencorr-state'
        (out/'.opencorr-tmp-9999999-1').mkdir()
        (state/'.opencorr-tmp-9999999-2').symlink_to(self.inputs/'ref.pgm')
        (out/'.opencorr-tmp-9999999-3').write_bytes(b'orphan payload')
        run=self.run_cli(out)
        self.assertIn('Verified complete run',run.stderr)
        self.assertIn('not a regular file',run.stderr)
        self.assertIn('Archived 1 abandoned private file(s)',run.stderr)
        self.assertEqual(hashes(out,'.bin'),two)
        self.assertFalse((out/'.opencorr-tmp-9999999-3').exists())
        self.assertEqual(len(list((state/'quarantine').rglob('.opencorr-tmp-9999999-3'))),1)
        self.set_targets(4);run=self.run_cli(out)  # exercises the sweep after finish()
        self.assertIn('not a regular file',run.stderr)
        self.assertTrue((out/'.opencorr-tmp-9999999-1').is_dir())
        self.assertTrue((state/'.opencorr-tmp-9999999-2').is_symlink())
        fresh=self.root/'fresh';self.run_cli(fresh)
        self.assertEqual(hashes(out,'.bin'),hashes(fresh,'.bin'))

    def test_unreadable_metadata_is_an_io_fault_not_damage(self):
        if os.geteuid()==0: self.skipTest('chmod 000 does not deny reads to root')
        out=self.root/'out';self.set_targets(2);self.run_cli(out);before=hashes(out,'.bin')
        state=out/'.opencorr-state';complete=state/'complete.json'
        stats={p.name:(p.stat().st_ino,p.stat().st_mtime_ns) for p in out.glob('frame_*.bin')}
        complete.chmod(0o000)
        try:
            for extra in ([],['--repair']):
                run=self.run_cli(out,extra=extra,success=False)
                self.assertEqual(run.returncode,1)
                self.assertIn(str(complete),run.stderr)
                self.assertIn('errno=%d'%errno.EACCES,run.stderr)
                self.assertIn(os.strerror(errno.EACCES),run.stderr)
                self.assertNotIn('use --repair',run.stderr)
                self.assertFalse((state/'quarantine').exists())
        finally:
            complete.chmod(0o600)
        run=self.run_cli(out)
        self.assertIn('Verified complete run',run.stderr)
        self.assertEqual(hashes(out,'.bin'),before)
        self.assertEqual(stats,{p.name:(p.stat().st_ino,p.stat().st_mtime_ns) for p in out.glob('frame_*.bin')})
        complete.write_text('{truncated')
        self.assertIn('--repair',self.run_cli(out,success=False).stderr)
        self.run_cli(out,extra=['--repair'])
        self.assertEqual(hashes(out,'.bin'),before)
        self.assertEqual(len(list((state/'quarantine').rglob('complete.json'))),1)

    def test_reserved_names_that_are_not_regular_files_survive_both_modes(self):
        out=self.root/'out';self.set_targets(2);self.run_cli(out);two=hashes(out,'.bin')
        state=out/'.opencorr-state'
        (out/'.opencorr-tmp-8888888-1').mkdir()
        (state/'.opencorr-tmp-8888888-2').symlink_to(self.inputs/'ref.pgm')
        (out/'.opencorr-tmp-nondigits').write_bytes(b'malformed reserved name')
        (out/'.opencorr-tmp-8888888-3').write_bytes(b'orphan payload')
        kept=(out/'.opencorr-tmp-8888888-1',state/'.opencorr-tmp-8888888-2',out/'.opencorr-tmp-nondigits')
        marks={p:(p.lstat().st_ino,p.lstat().st_mtime_ns) for p in kept}
        for extra in (['--repair'],[]):
            run=self.run_cli(out,extra=extra)
            self.assertIn('Verified complete run',run.stderr)
            self.assertIn('not a regular file',run.stderr)
            self.assertIn('unrecognized reserved name',run.stderr)
            self.assertEqual(hashes(out,'.bin'),two)
            self.assertTrue((out/'.opencorr-tmp-8888888-1').is_dir())
            self.assertTrue((state/'.opencorr-tmp-8888888-2').is_symlink())
            self.assertEqual(marks,{p:(p.lstat().st_ino,p.lstat().st_mtime_ns) for p in kept})
        self.assertFalse((out/'.opencorr-tmp-8888888-3').exists())
        self.assertEqual(len(list((state/'quarantine').rglob('.opencorr-tmp-8888888-3'))),1)

    def test_async_diagnostics_failure_is_propagated_and_resumable(self):
        for policy in ('rename','fsync'):
            extra=['--diagnostics','--durability',policy]
            out=self.root/policy
            self.run_cli(out,extra=extra,fault='publish-error',target='frame_000001.diagnostics.csv',success=False)
            self.assertFalse((out/'.opencorr-state/complete.json').exists())
            self.run_cli(out,extra=extra)
            fresh=self.root/(policy+'-fresh');self.run_cli(fresh,extra=extra)
            self.assertEqual(hashes(out,'.bin'),hashes(fresh,'.bin'))
            self.assertEqual(hashes(out/'diagnostics','.csv'),hashes(fresh/'diagnostics','.csv'))

    def test_backfilling_missing_old_frame_does_not_promote_appended_contract(self):
        # review-2026-11-18 #4: when an append run backfills a missing frame from
        # the prior target list and then fails before publishing any appended
        # target, contract.json must keep the prior target list so the caller can
        # either resume the original list or retry with a fixed appended image.
        out = self.root / "out"
        self.set_targets(2)
        self.run_cli(out)
        two = hashes(out, ".bin")
        # Remove the first old frame and completion record to force backfill.
        (out / "frame_000000.bin").unlink()
        (out / ".opencorr-state/complete.json").unlink()
        (out / "manifest.opencorr-raw.json").unlink()

        bad_tar = self.inputs / "tar2_corrupt.pgm"
        bad_tar.write_bytes(b"not-a-valid-pgm-image")
        self.listing.write_text(
            f"{self.inputs}/tar0.pgm frame_000000.csv\n"
            f"{self.inputs}/tar1.pgm frame_000001.csv\n"
            f"{bad_tar} frame_000002.csv\n"
        )
        run = self.run_cli(out, success=False)
        self.assertNotEqual(run.returncode, 0)
        # Old frame 0 was backfilled, but no appended frame was published.
        self.assertTrue((out / "frame_000000.bin").is_file())
        self.assertFalse((out / "frame_000002.bin").exists())
        contract = json.loads((out / ".opencorr-state/contract.json").read_text())
        self.assertEqual(len(contract["targets"]), 2)
        self.assertTrue((out / ".opencorr-state/contract.pending.json").is_file())

        # Recovery path A: original 2-target list still resumes and completes.
        copy_short = self.root / "out-short"
        shutil.copytree(out, copy_short)
        self.set_targets(2)
        self.run_cli(copy_short)
        self.assertEqual(hashes(copy_short, ".bin"), two)

        # Recovery path B: replacing the broken 3rd target succeeds and promotes.
        self.set_targets(3)
        self.run_cli(out)
        self.assertFalse((out / ".opencorr-state/contract.pending.json").exists())
        contract_after = json.loads((out / ".opencorr-state/contract.json").read_text())
        self.assertEqual(len(contract_after["targets"]), 3)
        fresh3 = self.root / "fresh3"
        self.run_cli(fresh3)
        self.assertEqual(hashes(out, ".bin"), hashes(fresh3, ".bin"))

    def test_backfilling_an_old_diagnostics_file_does_not_promote_the_append(self):
        # code-review-2026-12-22, follow-up W-6: every target of a raw-pack run names frames.ocraw, so
        # the diagnostics file of a recorded target passed for an appended output, and writing it
        # again made the longer list the only valid one before any appended frame existed.
        for fmt in ("raw", "raw-pack"):
            with self.subTest(format=fmt):
                out = self.root / fmt
                self.set_targets(2)
                self.run_cli(out, fmt, ["--diagnostics"])
                state, old = out / ".opencorr-state", out / "diagnostics/frame_000000.diagnostics.csv"
                content = old.read_bytes()
                old.unlink()
                (state / "complete.json").unlink()

                self.set_targets(3)
                bad = self.inputs / "corrupt.pgm"
                bad.write_bytes(b"not-a-valid-pgm-image")
                self.listing.write_text(self.listing.read_text().replace("tar2.pgm", bad.name))
                self.run_cli(out, fmt, ["--diagnostics"], success=False)
                self.assertEqual(old.read_bytes(), content)
                self.assertEqual(len(json.loads((state / "contract.json").read_text())["targets"]), 2)
                self.assertTrue((state / "contract.pending.json").is_file())

                self.set_targets(2)
                self.run_cli(out, fmt, ["--diagnostics"])
                self.assertEqual(self.verify_only(out)["status"], "complete")
                self.set_targets(3)
                self.run_cli(out, fmt, ["--diagnostics"])
                self.assertEqual(self.verify_only(out)["status"], "complete")

    def test_raw_resume_from_different_cwd_with_absolute_paths(self):
        # review-2026-11-18 #6: a raw run recorded with relative paths in one
        # cwd must still verify and append from a different cwd using absolute paths.
        out = self.root / "raw_rel"
        rel_list = self.inputs / "targets_rel.txt"
        rel_list.write_text("tar0.pgm frame_000000.csv\ntar1.pgm frame_000001.csv\n")
        cmd = [
            str(args.binary), "--multi-frame", "--ref", "ref.pgm",
            "--tar-list", "targets_rel.txt", "--output-dir", str(out),
            "7", "5", "--threads", "2", "--gpu-device", "0", "--output-format", "raw",
        ]
        init = subprocess.run(cmd, cwd=self.inputs, capture_output=True, text=True, timeout=120)
        self.assertEqual(init.returncode, 0, init.stderr)
        manifest = json.loads((out / "manifest.opencorr-raw.json").read_text())
        self.assertEqual([f["tar_path"] for f in manifest["frames"]], ["tar0.pgm", "tar1.pgm"])
        two = hashes(out, ".bin")

        other_cwd = self.root / "other_cwd"
        other_cwd.mkdir()
        self.set_targets(2)
        resumed = self.run_cli(out, cwd=other_cwd)
        self.assertIn("Verified complete run", resumed.stderr)
        self.assertEqual(hashes(out, ".bin"), two)

        # Negative guard: tampered relative tar_path must still be rejected.
        tampered = self.root / "raw_tampered"
        shutil.copytree(out, tampered)
        bad_manifest = json.loads((tampered / "manifest.opencorr-raw.json").read_text())
        bad_manifest["frames"][0]["tar_path"] = "other_image.pgm"
        (tampered / "manifest.opencorr-raw.json").write_text(json.dumps(bad_manifest))
        (tampered / ".opencorr-state/complete.json").unlink()
        rejected = self.run_cli(tampered, cwd=other_cwd, success=False)
        self.assertIn("existing raw manifest does not describe the requested frames", rejected.stderr)

        # Appending a 3rd frame from other_cwd with absolute paths also succeeds.
        self.set_targets(3)
        self.run_cli(out, cwd=other_cwd)
        fresh3 = self.root / "fresh3"
        self.run_cli(fresh3)
        self.assertEqual(hashes(out, ".bin"), hashes(fresh3, ".bin"))



if __name__=='__main__':
    suite=unittest.defaultTestLoader.loadTestsFromTestCase(OutputIntegrityTests)
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    (ROOT/'test-summary.json').write_text(json.dumps({'tests':result.testsRun,'failures':len(result.failures),'errors':len(result.errors),'skips':len(result.skipped),'pass':result.wasSuccessful()},indent=2)+'\n')
    raise SystemExit(0 if result.wasSuccessful() else 1)
