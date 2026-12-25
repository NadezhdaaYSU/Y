#!/usr/bin/env python3
"""Certified cube-and-conquer with Y's own tools: cube, cdcl, lrat_check, stitch.

    cnc.py FORMULA.cnf WORKDIR [--cubes N] [--jobs J] [--setting S]
           [--one-proof] [--keep] [--resume] [--bin DIR]
    cnc.py FORMULA.cnf WORKDIR --sample S [--seed X] [--timeout T] [--cubes N] ...

Splits the formula into about N cubes (500), solves each with cdcl, J at once
(all cores), and has lrat_check check every proof. Prints and exits as cdcl
does: `s SATISFIABLE` and a model (10), `s UNSATISFIABLE` (20), or
`s UNKNOWN` (1) with the reason. WORKDIR/result.json records what was checked.

What the answer rests on:
- UNSATISFIABLE, piece by piece (the default): lrat_check said `s VERIFIED`
  and `c piece K of N` for every K from 0 to N, each time on the same formula
  and the same cube file (their SHA-256 are taken before and after the run and
  recorded). Piece 0 shows that the cubes leave nothing out, piece K that cube
  K holds no model. Proofs are deleted once checked (--keep keeps them).
  Trusted: lrat_check, and this script for running all N + 1 and reading what
  it says.
- UNSATISFIABLE with --one-proof: stitch makes one proof WORKDIR/proof.lrat of
  the formula itself, and lrat_check, called with the formula and that proof
  only, said `s VERIFIED`. Trusted: lrat_check. The file is about a third
  larger than the pieces' proofs together.
- SATISFIABLE: every clause of the formula, read again here, holds a literal
  of the model printed.
cube, cdcl and stitch are not trusted.

A long run can be stopped (Ctrl-C, SIGTERM, a crash, the power) and taken up
again: run the same command with --resume. Each piece is written to
WORKDIR/journal once lrat_check has said `s VERIFIED` for it, and --resume
skips the pieces there and uses the cube file in WORKDIR again (--cubes is
then not used). The journal starts with the SHA-256 of the formula,
the cube file and the lrat_check program it was written for, and a resumed
run refuses one written for any other. A resumed UNSAT answer also trusts
the journal as this script wrote it (`from_journal` in result.json counts the
pieces taken from it); for one that trusts nothing more, run again without
--resume. --resume is for piece by piece only.

--sample S estimates what a run would cost without doing it: it makes the N
cubes, cuts pieces 1 to N into S runs of equal length, solves and checks
piece 0 and one piece drawn at random (seed X) from each run, and writes the
estimate of the total solving time to result.json: piece 0 plus, for each
run, its length times the time of its piece, with a 90% interval from the
differences of neighbouring runs (normal approximation). Drawing from each
run, not from all N at once, matters because the cuber writes its hardest
pieces first. A piece still running after T seconds is stopped and counted as
T, so the estimate is then a lower bound. The answer is `s UNKNOWN` (exit 1)
unless a piece has a model, which is checked as above.
"""
import argparse
import hashlib
import json
import os
import random
import signal
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def clauses(path):
    out, cur = [], []
    with open(path) as f:
        for line in f:
            if line[:1] in ("c", "p"):
                continue
            for t in line.split():
                if t == "0":
                    out.append(cur)
                    cur = []
                else:
                    cur.append(int(t))
    return out


class Run:
    """The pieces of one formula, solved and checked by J workers."""

    def __init__(self, a):
        self.a = a
        self.cubes = os.path.join(a.workdir, "cubes")
        self.proofs = os.path.join(a.workdir, "p")
        self.lock = threading.Lock()
        self.children = set()
        self.stop = False
        self.why = None      # why there is no answer
        self.model = None
        self.solve = []      # seconds of each piece solved
        self.check = 0.0
        self.bytes = 0
        self.journal = os.path.join(a.workdir, "journal")
        self.jfd = None
        self.from_journal = 0
        self.ran = 0         # pieces solved in this run
        self.ran_solve = 0.0
        self.times = {}      # piece -> (solving, checking) seconds
        self.cut = []        # pieces stopped at --timeout

    def tool(self, name):
        return os.path.join(self.a.bin, name)

    def call(self, *cmd, timeout=None):
        """(exit code, output), or None when the run has been stopped; exit code "timeout" past timeout seconds."""
        with self.lock:
            if self.stop:
                return None
            p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            self.children.add(p)
        try:
            out = p.communicate(timeout=timeout)[0]
        except subprocess.TimeoutExpired:
            p.kill()
            p.communicate()
            with self.lock:
                self.children.discard(p)
            return None if self.stop else ("timeout", "")
        with self.lock:
            self.children.discard(p)
            if self.stop:
                return None
        return p.returncode, out

    def end(self, why=None, model=None):
        """Stops every piece; the first caller's reason or model stands."""
        with self.lock:
            if self.stop:
                return
            self.stop, self.why, self.model = True, why, model
            for p in self.children:
                p.send_signal(signal.SIGKILL)

    def piece(self, k):
        a, proof = self.a, f"{self.proofs}.{k}"
        t = time.monotonic()
        r = self.call(self.tool("cdcl"), a.formula, proof, str(a.setting), self.cubes, str(k),
                      timeout=a.timeout if a.sample else None)
        if r is None:
            return
        t = time.monotonic() - t
        if r[0] == "timeout":
            if os.path.exists(proof):
                os.remove(proof)
            with self.lock:
                self.cut.append(k)
                self.times[k] = (a.timeout, 0.0)
            return
        if r[0] < 0:
            return self.end(why=f"cdcl on piece {k} was stopped by signal {-r[0]}; the same command with --resume goes on")
        if r[0] == 10:
            return self.end(model=[int(x) for l in r[1].splitlines() if l.startswith("v") for x in l.split()[1:] if x != "0"])
        if r[0] != 20:
            return self.end(why=f"cdcl gave no answer on piece {k} (exit {r[0]}): {r[1].strip()[-200:]}")
        size = os.path.getsize(proof)
        c = 0.0
        if not a.one_proof:
            c = time.monotonic()
            r = self.call(self.tool("lrat_check"), a.formula, proof, self.cubes, str(k))
            if r is None:
                return
            c = time.monotonic() - c
            if r[0] < 0:
                return self.end(why=f"lrat_check on piece {k} was stopped by signal {-r[0]}; the same command with --resume goes on")
            said = r[1].splitlines()
            if r[0] != 0 or said[-2:] != [f"c piece {k} of {self.n}", "s VERIFIED"]:
                return self.end(why=f"the proof of piece {k} does not check: {r[1].strip()[-200:]}")
            if not a.keep:
                os.remove(proof)
        with self.lock:
            if self.jfd is not None:
                os.write(self.jfd, f"{k} {t:.3f} {c:.3f} {size}\n".encode())
                os.fsync(self.jfd)
            self.solve.append(t)
            self.times[k] = (t, c)
            self.check += c
            self.bytes += size
            self.ran += 1
            self.ran_solve += t
            done, ran, left = len(self.solve), self.ran, self.total - len(self.solve)
            per = self.ran_solve / ran
        step = max(1, self.total // (10 if self.total < 5000 else 100))
        if not a.quiet and done % step == 0:
            print(f"c {done} of {self.total} pieces, {time.monotonic() - self.t0:.1f} s; "
                  f"about {per * left / a.jobs:.0f} s to go", flush=True)

    def main(self):
        a = self.a
        self.t0 = time.monotonic()
        os.makedirs(a.workdir, exist_ok=True)
        rec = {"formula": os.path.basename(a.formula), "formula_sha256": sha256(a.formula)}
        checker = sha256(self.tool("lrat_check"))
        done_before = set()
        if a.resume and os.path.exists(self.journal):
            try:
                done_before = self.read_journal(rec["formula_sha256"], checker)
            except ValueError as e:
                self.why = f"--resume: {e}"
                return self.report(rec)
        else:
            r = subprocess.run([self.tool("cube"), a.formula, self.cubes, str(a.cubes)], capture_output=True, text=True)
            if r.returncode != 0:
                self.why = "cube: " + r.stdout.strip()
                return self.report(rec)
            with open(self.cubes) as f:
                self.n = sum(1 for _ in f)
        rec.update(cubes=self.n, cubes_sha256=sha256(self.cubes), setting=a.setting, jobs=a.jobs,
                   split_seconds=round(time.monotonic() - self.t0, 2))
        if not a.one_proof and not a.sample:
            if not done_before:
                with open(self.journal, "w") as f:
                    f.write(f"cnc-journal 1 {rec['formula_sha256']} {rec['cubes_sha256']} {checker} {self.n}\n")
            self.jfd = os.open(self.journal, os.O_WRONLY | os.O_APPEND)
        for sig in (signal.SIGINT, signal.SIGTERM):
            signal.signal(sig, lambda *_: self.end(why="stopped by a signal; the same command with --resume goes on"))
        todo = [k for k in range(self.n + 1) if k not in done_before]
        if a.sample:
            rng, sn = random.Random(a.seed), min(a.sample, self.n)
            self.runs = [(i * self.n // sn + 1, (i + 1) * self.n // sn) for i in range(sn)]
            todo = [0] + [rng.randint(lo, hi) for lo, hi in self.runs]
        self.total = len(todo) if a.sample else self.n + 1
        with ThreadPoolExecutor(a.jobs) as ex:
            list(ex.map(self.piece, todo))
        if a.sample:
            return self.estimate(rec, todo)
        if self.jfd is not None:
            os.close(self.jfd)
            rec.update(from_journal=self.from_journal, journal_sha256=sha256(self.journal))
        done = not self.stop and len(self.solve) == self.n + 1
        rec.update(pieces_done=len(self.solve), solve_seconds=round(sum(self.solve), 2),
                   longest_piece=round(max(self.solve, default=0), 2), check_seconds=round(self.check, 2), proof_bytes=self.bytes)
        if done and a.one_proof:
            done = self.stitch(rec)
        if self.model is not None and not self.model_holds():
            self.model, self.why = None, "cdcl's model does not satisfy the formula"
        if (sha256(a.formula), sha256(self.cubes)) != (rec["formula_sha256"], rec["cubes_sha256"]):
            done, self.model, self.why = False, None, "the formula or the cubes changed during the run"
        return self.report(rec, done)

    def estimate(self, rec, todo):
        """piece 0 plus each run's length times its piece's time, with a 90% interval."""
        a = self.a
        if self.model is not None and not self.model_holds():
            self.model, self.why = None, "cdcl's model does not satisfy the formula"
        if self.model is None and self.why is None and len(self.times) == len(todo):
            sam = [self.times[k][0] for k in todo[1:]]
            chk = [self.times[k][1] for k in todo[1:]]
            mean = sum(sam) / max(1, len(sam))
            ys = [(hi - lo + 1) * t for (lo, hi), t in zip(self.runs, sam)]
            spread = 1.645 * sum((ys[j] - ys[j + 1]) ** 2 for j in range(0, len(ys) - 1, 2)) ** 0.5
            p0 = self.times[0][0]
            total = p0 + sum(ys)
            est = {"estimate_solve_seconds": round(total, 1), "low": round(max(p0, total - spread), 1),
                   "high": round(total + spread, 1)}
            rec.update(sample=len(sam), seed=a.seed, timeout=a.timeout, stopped_at_timeout=len(self.cut),
                       piece0_seconds=round(p0, 2), sample_mean=round(mean, 3), sample_longest=round(max(sam, default=0), 2),
                       sample_check_mean=round(sum(chk) / max(1, len(chk)), 3),
                       sampled=[[k, round(self.times[k][0], 3), round(self.times[k][1], 3)] for k in todo], **est)
            if not a.quiet:
                print(f"c estimate of the solving time: {est['estimate_solve_seconds']} s "
                      f"(90%: {est['low']} to {est['high']}), about {est['estimate_solve_seconds'] / a.jobs:.0f} s on "
                      f"{a.jobs} cores; checking about {self.n * rec['sample_check_mean']:.0f} s more"
                      + (f"; {len(self.cut)} pieces stopped at {a.timeout} s, so a lower bound" if self.cut else ""))
            self.why = f"a sample of {len(sam)} of the {self.n} pieces and piece 0, not a refutation"
        return self.report(rec, False)

    def read_journal(self, formula, checker):
        """The pieces a stopped run has checked, or ValueError if the journal is not for this run."""
        with open(self.journal) as f:
            text = f.read()
        lines = text.split("\n")
        head = lines[0].split()
        if len(head) != 6 or head[:2] != ["cnc-journal", "1"] or not head[5].isdigit():
            raise ValueError("WORKDIR/journal does not start as a journal of this script does")
        if not os.path.exists(self.cubes):
            raise ValueError("the cube file of the journal is missing")
        cubes = sha256(self.cubes)
        for name, want, have in (("formula", head[2], formula), ("cube file", head[3], cubes),
                                 ("lrat_check program", head[4], checker)):
            if want != have:
                raise ValueError(f"the journal was written for another {name}")
        with open(self.cubes) as f:
            self.n = sum(1 for _ in f)
        if self.n != int(head[5]):
            raise ValueError("the journal was written for another number of cubes")
        done = set()
        # the last line is cut short if the run stopped while writing it: left out
        for line in lines[1:-1]:
            w = line.split()
            try:
                if len(w) != 4 or not w[0].isdigit() or int(w[0]) > self.n or not w[3].isdigit():
                    raise ValueError
                k, solve, check = int(w[0]), float(w[1]), float(w[2])
            except ValueError:
                raise ValueError(f"the journal has a line it cannot read: {line[:80]!r}") from None
            if k in done:
                continue
            done.add(k)
            self.solve.append(solve)
            self.check += check
            self.bytes += int(w[3])
        self.from_journal = len(done)
        if lines[-1] != "":
            with open(self.journal, "w") as f:
                f.write("\n".join(lines[:-1]) + "\n")
        return done

    def stitch(self, rec):
        a, one = self.a, os.path.join(self.a.workdir, "proof.lrat")
        t = time.monotonic()
        r = subprocess.run([self.tool("stitch"), a.formula, self.cubes, self.proofs, one], capture_output=True, text=True)
        if r.returncode != 0:
            self.why = "stitch: " + r.stdout.strip()
            return False
        c = time.monotonic()
        r = subprocess.run([self.tool("lrat_check"), a.formula, one], capture_output=True, text=True)
        rec.update(stitch_seconds=round(c - t, 2), check_seconds=round(time.monotonic() - c, 2),
                   one_proof_bytes=os.path.getsize(one), one_proof_sha256=sha256(one))
        if r.returncode != 0 or r.stdout.splitlines()[-1:] != ["s VERIFIED"]:
            self.why = "the stitched proof does not check: " + r.stdout.strip()[-200:]
            return False
        if not a.keep:
            for k in range(self.n + 1):
                os.remove(f"{self.proofs}.{k}")
        return True

    def model_holds(self):
        true = set(self.model)
        return not any(-x in true for x in true) and all(any(x in true for x in c) for c in clauses(self.a.formula))

    def report(self, rec, done=False):
        answer, code = "UNKNOWN", 1
        if self.model is not None:
            answer, code = "SATISFIABLE", 10
        elif done and self.why is None:
            answer, code = "UNSATISFIABLE", 20
        rec.update(answer=answer, checked="one proof" if self.a.one_proof else "a sample" if self.a.sample else "piece by piece", reason=self.why,
                   wall_seconds=round(time.monotonic() - self.t0, 2))
        with open(os.path.join(self.a.workdir, "result.json"), "w") as f:
            json.dump(rec, f, indent=1)
            f.write("\n")
        if self.why:
            print("c " + self.why.replace("\n", " "))
        if code == 20 and not self.a.quiet:
            print(f"c {rec['cubes'] + 1} pieces, {rec['proof_bytes'] / 1e6:.1f} MB of proofs, all checked; "
                  f"solving {rec['solve_seconds']} s, longest {rec['longest_piece']} s, wall {rec['wall_seconds']} s")
        print("s " + answer)
        if self.model is not None:
            print("v " + " ".join(map(str, self.model)) + " 0")
        return code


def at_least_one(s):
    n = int(s)
    if n < 1:
        raise argparse.ArgumentTypeError("at least 1")
    return n


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("formula")
    p.add_argument("workdir")
    p.add_argument("--cubes", type=at_least_one, default=500)
    p.add_argument("--jobs", type=at_least_one, default=os.cpu_count() or 1)
    p.add_argument("--setting", type=int, choices=(0, 1, 2), default=2)
    p.add_argument("--one-proof", action="store_true")
    p.add_argument("--keep", action="store_true")
    p.add_argument("--quiet", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--sample", type=at_least_one)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--timeout", type=float)
    p.add_argument("--bin", default=HERE)
    a = p.parse_args()
    if a.resume and a.one_proof:
        p.error("--resume is for piece by piece only, not with --one-proof")
    if a.sample and (a.resume or a.one_proof):
        p.error("--sample takes neither --resume nor --one-proof")
    if a.timeout is not None and not a.sample:
        p.error("--timeout is for --sample only")
    sys.exit(Run(a).main())
