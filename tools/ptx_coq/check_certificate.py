#!/usr/bin/env python3
"""Check the certificate `--emit-ptx` wrote beside exact_pv's PTX.

    python3 tools/ptx_coq/check_certificate.py CERT.v FILE.ptx [--proofs DIR]

Accepts only if all of this holds:

1. `coqc` accepts the certificate, in a fresh directory holding the
   repository's proofs and nothing else.
2. A second file, written HERE from the bytes of FILE.ptx, is accepted too. It
   says that Coq prints the certificate's kernel back to exactly those bytes,
   that the kernel is well formed, and that every launch meeting the contract
   ends with the source's sums. The statement is this script's own, so a
   certificate that proves something weaker under the same name is refused.
3. Coq reports each of those three theorems "Closed under the global context":
   nothing was assumed or admitted on the way.

So the certificate's own words are not trusted, only the terms it defines. What
IS trusted: `coqc`, and the definitions in proofs/ the statement is made of
(`contract`, `source_sum`, `step`, ...); the certificate's header lists the
rest. Exit status 0 means accepted; every other status is a refusal, with the
reason on standard error.

It runs coqc on ten proofs, up to four at a time, then on the certificate and
on the second file (some 15 s in all).
"""
import argparse
import re
import resource
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
ROOT = "ExactPvPtxLaunch"          # the proof the statement below is made of
MEMORY = 4 << 30                  # per coqc; one uses under 1 GB
WORKERS = 4
SECONDS = 300

STATEMENT = """forall L, contract L ->
  (forall n M i why, ran K L n M -> (i < thread_count L)%nat ->
     step K (env_of K L i) (on (threads M i) (shared M)) <> Fault why)
  /\\ (forall n M, ran K L n M -> (n <= thread_count L * thread_steps L)%nat)
  /\\ (exists M, ran K L (thread_count L * thread_steps L) M /\\ ended K L M)
  /\\ (forall n M, ran K L n M -> ended K L M ->
       (forall b q d, 0 <= b < B L -> 0 <= q < Q L -> 0 <= d < D L ->
          int64_at (shared M) (Out_ptr L + 8 * ((b * Q L + q) * D L + d))
            = Some (source_sum L b q d))
       /\\ (forall x, ~ (Out_ptr L <= x < Out_ptr L + 8 * (B L * Q L * D L)) ->
             shared M x = before L x))"""


class Refused(Exception):
    """The certificate does not establish the claim about this PTX file."""


def requires(source):
    """The files of this development a proof requires (standard library left out)."""
    names = []
    for line in re.findall(r"^Require (?:Import |Export )?([^.]*(?:\n[^.]*)?)\.\s*$", source, re.M):
        names += [n for n in line.split() if not n.startswith("Coq")]
    return names


def closure(proofs, root):
    """`root` and all it requires: {name: the names it needs first}."""
    needs, todo = {}, [root]
    while todo:
        name = todo.pop()
        if name in needs:
            continue
        path = proofs / f"{name}.v"
        if not path.is_file():
            raise Refused(f"{path} is missing")
        needs[name] = [n for n in requires(path.read_text()) if (proofs / f"{n}.v").is_file()]
        todo += needs[name]
    return needs


def compile_all(directory, needs):
    """coqc on every proof, each after what it needs, WORKERS at a time."""
    done = set()
    with ThreadPoolExecutor(WORKERS) as pool:
        running = {}
        while len(done) < len(needs):
            for name, first in needs.items():
                if name not in done and name not in running.values() and done.issuperset(first):
                    running[pool.submit(coqc, directory, name)] = name
            if not running:
                raise Refused(f"these proofs require each other: {sorted(set(needs) - done)}")
            for job in wait(running, return_when=FIRST_COMPLETED).done:
                job.result()
                done.add(running.pop(job))


def coqc(directory, name):
    """Compile one file; its output, or Refused."""
    try:
        run = subprocess.run(
            ["coqc", "-w", "none", "-Q", ".", "", f"{name}.v"], cwd=directory,
            capture_output=True, text=True, timeout=SECONDS,
            preexec_fn=lambda: resource.setrlimit(resource.RLIMIT_DATA, (MEMORY, MEMORY)))
    except FileNotFoundError:
        raise Refused("coqc is not on the PATH")
    except subprocess.TimeoutExpired:
        raise Refused(f"coqc took more than {SECONDS} s on {name}.v")
    if run.returncode != 0:
        raise Refused(f"coqc refuses {name}.v:\n{(run.stdout + run.stderr).strip()}")
    return run.stdout


def coq_string(data):
    """The bytes as a Coq string: a doubled quote is the only escape."""
    for byte in data:
        if not (byte == 10 or 32 <= byte < 127):
            raise Refused(f"the PTX file holds byte {byte:#04x}, which the proof's reader never accepts")
    return '"' + data.decode("ascii").replace('"', '""') + '"'


def probe(cert, ptx):
    """The second file: what the certificate has to establish, said here."""
    return f"""From Stdlib Require Import ZArith List String.
Require Import PtxSubset PtxThreads ExactPvPtxLaunch.
Require {cert}.
Local Open Scope Z_scope.
Definition the_file : string :=
{coq_string(ptx)}%string.
Notation K := {cert}.emitted.
Theorem the_kernel_is_the_file : print_kernel K = the_file.
Proof. exact {cert}.emitted_prints_back. Qed.
Theorem the_kernel_is_well_formed : wf_kernel K = true.
Proof. exact {cert}.emitted_is_well_formed. Qed.
Theorem the_kernel_gives_the_source_sums : {STATEMENT}.
Proof. exact {cert}.this_ptx_computes_the_source_sums. Qed.
Print Assumptions the_kernel_is_the_file.
Print Assumptions the_kernel_is_well_formed.
Print Assumptions the_kernel_gives_the_source_sums.
"""


def check(cert_path, ptx_path, proofs, compiled=None):
    """Raise Refused unless the certificate holds for the PTX file.

    `compiled`: a directory where the proofs are compiled already (the tests
    pass one, so that each case does not compile them again).
    """
    cert = Path(cert_path).stem
    if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", cert):
        raise Refused(f"`{cert}` cannot be a Coq module name")
    needed = closure(proofs, ROOT)
    if cert in needed or (proofs / f"{cert}.v").exists() or cert == "the_check":
        raise Refused(f"the certificate has the name of a proof, {cert}")
    ptx = Path(ptx_path).read_bytes()
    with tempfile.TemporaryDirectory(prefix="y_exact_pv_check_") as tmp:
        tmp = Path(tmp)
        for name in needed:
            shutil.copy(proofs / f"{name}.v", tmp)
            if compiled:
                shutil.copy(Path(compiled) / f"{name}.vo", tmp)
        if not compiled:
            compile_all(tmp, needed)
        shutil.copy(cert_path, tmp / f"{cert}.v")
        coqc(tmp, cert)
        (tmp / "the_check.v").write_text(probe(cert, ptx))
        said = coqc(tmp, "the_check")
    closed = said.count("Closed under the global context")
    if closed != 3 or "Axioms" in said:
        raise Refused(f"{closed} of the 3 theorems are closed; Coq says:\n{said.strip()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("certificate")
    parser.add_argument("ptx")
    parser.add_argument("--proofs", type=Path, default=REPO / "proofs")
    parser.add_argument("--compiled", type=Path, help="a directory with the proofs' .vo files")
    args = parser.parse_args()
    try:
        check(args.certificate, args.ptx, args.proofs, args.compiled)
    except (Refused, OSError) as why:
        print(f"REFUSED: {why}", file=sys.stderr)
        return 1
    print(f"ACCEPTED: {args.ptx} computes the source's sums on every launch that meets the contract")
    return 0


if __name__ == "__main__":
    sys.exit(main())
