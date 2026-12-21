#!/usr/bin/env python3
"""Y's CPU JIT against C#, each in its normal configuration, timed together.

tools/benchmark_cpu_jit.py (the older harness) ran C# on .NET 8 with tiered
compilation off, so .NET's dynamic PGO never ran, pinned it to one logical CPU
(on which default .NET does not finish tiering up), warmed it with 12 calls,
and read the three string kernels' text straight out of a StringBuilder, whose
indexer walks its chunks; Y had a profile measured on the timed inputs. This
runner times, in interleaved processes on the same CPUs:

  y_default      Y, JitOptions::default() (every optimization, no profile)
  y_pgo          Y with a branch profile from 12 training calls per kernel
  cs10_pgo       C# on .NET 10 as it runs by default: tiered, dynamic PGO
  cs10_nopgo     C# on .NET 10 with the old setting: tiering and ReadyToRun off
  cs11_pgo       C# on .NET 11, default
  cs8_old        C# on .NET 8 with the old setting (the published configuration)

The C# string kernels call ToString() once and scan the string; the old
StringBuilder versions run too, as C#-only rows. Every kernel of every process
is warmed for at least --warm-seconds (C# also until nothing has been JIT
compiled for 500 ms) and timed in --rounds rounds of --calls calls. Outputs are
checked against the independent Python references of tools/benchmark_cpu_jit.py.
A C# kernel sample is dropped, and counted, if anything was JIT compiled while
it was timed, if its warmup hit the 30 s cap, or (tiered arms) if the JIT log
does not show the kernel's final code as full Tier1.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FAIR = ROOT / "benchmarks" / "cpu_jit" / "fair"
KERNELS = ("integer_branch", "recursive_fib", "float_recurrence", "indexed_memory", "unsigned_mix",
           "float_dot", "short_circuit", "binary_search", "string_scan", "vec_scan_append",
           "vec_dynamic_byte", "vec_dynamic_i64", "string_bulk_append", "string_scan_helper",
           "vec_scan_append_helper")
CS_ONLY = {"string_scan_stringbuilder": "string_scan",
           "string_bulk_append_stringbuilder": "string_bulk_append",
           "string_scan_helper_stringbuilder": "string_scan_helper"}
CS_METHOD = {"integer_branch": "IntegerBranch", "recursive_fib": "RecursiveFib",
             "float_recurrence": "FloatRecurrence", "indexed_memory": "IndexedMemory",
             "unsigned_mix": "UnsignedMix", "float_dot": "FloatDot", "short_circuit": "ShortCircuit",
             "binary_search": "BinarySearch", "string_scan": "StringScan",
             "vec_scan_append": "VecScanAppend", "vec_dynamic_byte": "VecDynamicByte",
             "vec_dynamic_i64": "VecDynamicI64", "string_bulk_append": "StringBulkAppend",
             "string_scan_helper": "StringScanHelper", "vec_scan_append_helper": "VecScanAppendHelper",
             "string_scan_stringbuilder": "StringScanStringBuilder",
             "string_bulk_append_stringbuilder": "StringBulkAppendStringBuilder",
             "string_scan_helper_stringbuilder": "StringScanHelperStringBuilder"}
FLOAT_KERNELS = ("float_recurrence", "float_dot")
# arm -> (engine, SDK option name, target framework, tiered?)
ARMS = {
    "y_default": ("y", None, None, None),
    "y_pgo": ("y", None, None, None),
    "cs10_pgo": ("csharp", "dotnet10", "net10.0", True),
    "cs10_nopgo": ("csharp", "dotnet10", "net10.0", False),
    "cs11_pgo": ("csharp", "dotnet11", "net11.0", True),
    "cs8_old": ("csharp", "dotnet8", "net8.0", False),
}
OLD_SETTING = {"DOTNET_TieredCompilation": "0", "COMPlus_TieredCompilation": "0",
               "DOTNET_ReadyToRun": "0", "COMPlus_ReadyToRun": "0"}


def load_references(calls):
    spec = importlib.util.spec_from_file_location("benchmark_cpu_jit", ROOT / "tools" / "benchmark_cpu_jit.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, module.references(calls, 250000, 25, 1000000, 262144, suite="helpers")


def games():
    def running(name):
        return subprocess.run(["pgrep", "-x", name], capture_output=True).returncode == 0
    return {"sober": running("sober"), "steam": running("steam")}


def command_output(command):
    try:
        result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, check=False)
        return result.stdout.strip() or result.stderr.strip()
    except OSError as error:
        return f"error: {error}"


def build(args, build_dir):
    subprocess.run(["cargo", "build", "--release", "--example", "cpu_jit_fair_bench"], cwd=ROOT, check=True)
    tfms = {ARMS[a][2]: ARMS[a][1] for a in args.arms if ARMS[a][0] == "csharp"}
    for tfm, sdk in tfms.items():
        dotnet = getattr(args, sdk)
        env = dict(os.environ, DOTNET_CLI_TELEMETRY_OPTOUT="1", DOTNET_NOLOGO="1",
                   DOTNET_CLI_HOME=str(build_dir / "dotnet_home"), NUGET_PACKAGES=str(build_dir / "nuget"))
        # Build from a copy so obj/ never lands in the source tree.
        source = build_dir / f"src_{tfm}"
        source.mkdir(parents=True, exist_ok=True)
        for name in ("CSharpFairBench.csproj", "Kernels.cs", "Program.cs", "NuGet.Config"):
            (source / name).write_bytes((FAIR / name).read_bytes())
        subprocess.run([dotnet, "build", "-c", "Release", f"-p:FairTfm={tfm}", "-o", str(build_dir / f"bin_{tfm}")],
                       cwd=source, env=env, check=True)


def run_arm(args, arm, build_dir, out, tag):
    engine, sdk, tfm, tiered = ARMS[arm]
    env = dict(os.environ)
    for name in list(env):
        if name.startswith(("DOTNET_", "COMPlus_")):
            del env[name]
    if engine == "y":
        command = [str(ROOT / "target" / "release" / "examples" / "cpu_jit_fair_bench"),
                   "pgo" if arm == "y_pgo" else "default", str(args.warm_seconds), str(args.rounds),
                   str(args.calls), str(args.training)]
    else:
        dotnet = getattr(args, sdk)
        env["DOTNET_ROOT"] = str(Path(dotnet).parent)
        env["DOTNET_JitStdOutFile"] = str(out / "jit" / f"{tag}.txt")
        env["DOTNET_JitDisasmSummary"] = "1"
        if not tiered:
            env.update(OLD_SETTING)
        command = [dotnet, str(build_dir / f"bin_{tfm}" / "CSharpFairBench.dll"),
                   str(args.warm_seconds), str(args.rounds), str(args.calls)]
    command = ["taskset", "-c", args.cpus] + command
    started = time.time()
    result = subprocess.run(command, env=env, capture_output=True, text=True)
    (out / "raw" / f"{tag}.json").write_text(result.stdout)
    (out / "raw" / f"{tag}.stderr").write_text(result.stderr)
    if result.returncode != 0:
        raise RuntimeError(f"{tag}: exit {result.returncode}: {result.stderr[-2000:]}")
    return json.loads(result.stdout), time.time() - started


def final_tiers(path):
    last = {}
    for line in path.read_text().splitlines():
        m = re.search(r"JIT compiled Program:(\w+)\(.*?\[([^,\]]+)", line)
        if m:
            last[m[1]] = m[2]
    return last


def check(module, refs, record, arm, tag, out):
    """Validate outputs; return {kernel: per-process median ms} without dropped samples, and drops."""
    engine, _, _, tiered = ARMS[arm]
    results = {item["name"]: item for item in record["results"]}
    wanted = set(KERNELS) | (set(CS_ONLY) if engine == "csharp" else set())
    if set(results) != wanted:
        raise ValueError(f"{tag}: kernel set {sorted(results)}")
    for name, item in results.items():
        base = CS_ONLY.get(name, name)
        expected = refs[base]
        if len(item["outputs"]) != len(expected):
            raise ValueError(f"{tag}/{name}: {len(item['outputs'])} outputs")
        for i, (actual, want) in enumerate(zip(item["outputs"], expected)):
            if base in FLOAT_KERNELS:
                module.assert_float(actual, want, f"{tag}/{name}/{i}")
            elif int(actual) != want:
                raise ValueError(f"{tag}/{name}/{i}: got {actual}, expected {want}")
    if results["indexed_memory"]["memory_hash"] != refs["memory_hash"]:
        raise ValueError(f"{tag}: memory contents differ from the Python reference")
    if results["short_circuit"]["counters"] != refs["counters"]:
        raise ValueError(f"{tag}: short-circuit side effects differ from the Python reference")
    tiers = final_tiers(out / "jit" / f"{tag}.txt") if engine == "csharp" else {}
    kept, drops = {}, []
    for name, item in results.items():
        reasons = []
        if engine == "csharp":
            if item["jit_during_timing"]:
                reasons.append(f"{item['jit_during_timing']} JIT compiles while timed")
            if item["warm_capped"]:
                reasons.append("warmup hit the 30 s cap")
            tier = tiers.get(CS_METHOD[name])
            if tiered and not (tier or "").startswith("Tier1 "):
                reasons.append(f"final code {tier!r}, not full Tier1")
        if reasons:
            drops.append({"process": tag, "kernel": name, "reasons": reasons})
        else:
            kept[name] = (statistics.median(item["round_ms"]), min(item["round_ms"]))
    return kept, drops, {CS_METHOD[n]: tiers.get(CS_METHOD[n]) for n in results} if tiers else {}


def summarize(samples, arms, repeats):
    """samples[(repeat, arm)] = {kernel: (median, min)}"""
    table = {}
    for arm in arms:
        for kernel in list(KERNELS) + list(CS_ONLY):
            medians = [samples[(r, arm)][kernel][0] for r in range(repeats) if kernel in samples.get((r, arm), {})]
            mins = [samples[(r, arm)][kernel][1] for r in range(repeats) if kernel in samples.get((r, arm), {})]
            if medians:
                table[(arm, kernel)] = {"median_ms": statistics.median(medians), "min_ms": min(mins),
                                        "processes": len(medians)}
    return table


def paired(samples, repeats, cs_arm, y_arm, kernel, cs_kernel=None):
    ratios = []
    for r in range(repeats):
        c = samples.get((r, cs_arm), {}).get(cs_kernel or kernel)
        y = samples.get((r, y_arm), {}).get(kernel)
        if c and y:
            ratios.append(c[0] / y[0])
    if not ratios:
        return None
    return {"median": statistics.median(ratios), "low": min(ratios), "high": max(ratios),
            "y_faster": sum(x > 1 for x in ratios), "pairs": len(ratios)}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, required=True, help="a new directory for the record")
    parser.add_argument("--dotnet8", help="dotnet of a .NET 8 SDK")
    parser.add_argument("--dotnet10", help="dotnet of a .NET 10 SDK")
    parser.add_argument("--dotnet11", help="dotnet of a .NET 11 SDK")
    parser.add_argument("--arms", nargs="+", default=list(ARMS), choices=list(ARMS))
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--warm-seconds", type=float, default=1.2)
    parser.add_argument("--rounds", type=int, default=11)
    parser.add_argument("--calls", type=int, default=32)
    parser.add_argument("--training", type=int, default=12)
    parser.add_argument("--cpus", default="2,3", help="taskset CPU list given to every process")
    parser.add_argument("--build-dir", type=Path, default=ROOT / "build_artifacts" / "cpu_jit_fair_build")
    parser.add_argument("--skip-build", action="store_true")
    args = parser.parse_args()
    for arm in args.arms:
        sdk = ARMS[arm][1]
        if sdk and not getattr(args, sdk):
            parser.error(f"arm {arm} needs --{sdk}")
    if args.output.exists():
        parser.error(f"{args.output} exists; give a new directory")
    out = args.output
    for sub in ("raw", "jit"):
        (out / sub).mkdir(parents=True)
    when = open(out / "when.txt", "w")

    def note(text):
        line = f"{datetime.now().astimezone().isoformat(timespec='seconds')} {text} games={games()}"
        print(line, flush=True)
        when.write(line + "\n")
        when.flush()

    note("start")
    if not args.skip_build:
        build(args, args.build_dir)
        note("built")
    module, refs = load_references(args.calls)
    note("references ready")
    metadata = {
        "arms": args.arms, "repeats": args.repeats, "warm_seconds": args.warm_seconds, "rounds": args.rounds,
        "calls": args.calls, "training": args.training, "cpus": args.cpus,
        "git_commit": command_output(["git", "rev-parse", "HEAD"]),
        "git_tracked_changes": len([l for l in command_output(["git", "status", "--porcelain", "--untracked-files=no"]).splitlines() if l]),
        "cpu": next((l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")), None),
        "kernel": os.uname().release, "rustc": command_output(["rustc", "--version"]),
        "sdks": {s: command_output([getattr(args, s), "--version"]) for s in ("dotnet8", "dotnet10", "dotnet11") if getattr(args, s)},
        "governors": {c: Path(f"/sys/devices/system/cpu/cpu{c}/cpufreq/scaling_governor").read_text().strip()
                      for c in args.cpus.split(",") if Path(f"/sys/devices/system/cpu/cpu{c}/cpufreq/scaling_governor").exists()},
    }
    samples, drops, tiers, runtimes = {}, [], {}, {}
    for r in range(args.repeats):
        order = args.arms[r % len(args.arms):] + args.arms[:r % len(args.arms)]
        for arm in order:
            tag = f"{r}_{arm}"
            record, seconds = run_arm(args, arm, args.build_dir, out, tag)
            kept, dropped, tier = check(module, refs, record, arm, tag, out)
            samples[(r, arm)] = kept
            drops += dropped
            if tier:
                tiers[tag] = tier
            runtimes[arm] = record.get("runtime") or f"Y, LLVM {record.get('llvm')}"
            note(f"repeat {r} {arm} ok {seconds:.1f} s, {len(dropped)} dropped")
    note("end")
    table = summarize(samples, args.arms, args.repeats)
    comparisons = [("cs10_pgo", "y_pgo"), ("cs10_nopgo", "y_default"), ("cs11_pgo", "y_pgo"),
                   ("cs10_pgo", "y_default"), ("cs8_old", "y_pgo")]
    pairs = {}
    for cs_arm, y_arm in comparisons:
        if cs_arm in args.arms and y_arm in args.arms:
            for kernel in KERNELS:
                pairs[f"{cs_arm}/{y_arm}/{kernel}"] = paired(samples, args.repeats, cs_arm, y_arm, kernel)
    summary = {"metadata": metadata, "runtimes": runtimes, "drops": drops,
               "table": {f"{a}/{k}": v for (a, k), v in table.items()}, "paired": pairs, "final_tiers": tiers}
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    lines = ["# Y CPU JIT against C#, each in its normal configuration", "",
             f"Runtimes: {json.dumps(runtimes)}", f"Dropped C# samples: {len(drops)}", "",
             "Median over processes of each process's median, ms per call:", "",
             "| kernel | " + " | ".join(args.arms) + " |", "|---|" + "---:|" * len(args.arms)]
    for kernel in list(KERNELS) + list(CS_ONLY):
        cells = [f"{table[(a, kernel)]['median_ms']:.4f}" if (a, kernel) in table else "" for a in args.arms]
        lines.append(f"| {kernel} | " + " | ".join(cells) + " |")
    lines += ["", "Paired ratios C# / Y (above 1: Y faster), median [low, high], Y faster in k of n pairs:", ""]
    for key, value in pairs.items():
        if value:
            lines.append(f"- {key}: {value['median']:.3f} [{value['low']:.3f}, {value['high']:.3f}], {value['y_faster']}/{value['pairs']}")
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    sys.exit(main())
