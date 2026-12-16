"""Deliberate breaks of the CPU interpreter's `.param` calls, `vprintf` and
`__assertfail` (python/y_lang/interpreter.py), one at a time.

Each break edits a copy of the repository's `python/` folder, never the
repository, and runs the interpreter tests that cover the new code with that
copy first on PYTHONPATH and the repository's target/release/liby.so. A
control copy with no edit must pass the same tests.

    python3 interpreter_breaks.py REPO SCRATCH > log.txt

SCRATCH must be a new, empty folder.
"""

import os
import shutil
import subprocess
import sys

BREAKS = {
    "I1 signed printed unsigned": ('elif conv[-1] == "u":', 'elif conv[-1] in "ud":'),
    "I2 __assertfail ignored": ("        if len(params) != 5:\n", "        return None\n        if len(params) != 5:\n"),
    "I3 varargs not aligned": ("            n = (n + width - 1) // width * width\n", ""),
    "I4 %% printed twice": ('                out.append("%")\n', '                out.append("%%")\n'),
    "I5 param args not copied": (
        "                sub.pvals[pname] = self._param_arg(frame, ins, lanes, fname, a).copy()\n",
        "                self._param_arg(frame, ins, lanes, fname, a)\n"),
    "I6 tag lookup takes the newest frame": (
        "owner = next((f for t, f in self._tags.values() if t == tag), None)",
        "owner = list(self._tags.values())[-1][1] if self._tags else None"),
    "I7 stores to undeclared param accepted": (
        "if not m or (m.group(1) not in frame.func.param_decls and m.group(1) not in results) or width > 8:",
        "if not m or width > 8:"),
    "I8 stores to a result refused": (
        "(m.group(1) not in frame.func.param_decls and m.group(1) not in results)",
        "(m.group(1) not in frame.func.param_decls)"),
}

T = "y_lang.tests.test_interpreter."
TESTS = [T + "StopsAtWhatTheGpuGetsWrong.test_a_y_check_stops_with_its_message_and_line",
         T + "StopsAtWhatTheGpuGetsWrong.test_every_thread_that_reaches_a_stop_prints_it",
         T + "StopsAtWhatTheGpuGetsWrong.test_a_vprintf_it_does_not_model_is_refused",
         T + "MatchesTheGpu.test_prints_and_stops_match_the_gpu",
         T + "MatchesTheGpu.test_integer_arithmetic",
         T + "MatchesTheGpu.test_vprintf_reads_the_buffer_of_the_function_that_made_it"]


def run(repo, copy):
    env = dict(os.environ, PYTHONPATH=copy, Y_LIB_PATH=os.path.join(repo, "target/release/liby.so"))
    r = subprocess.run([sys.executable, "-m", "unittest"] + TESTS, cwd=repo, env=env, capture_output=True, text=True)
    lines = [l for l in r.stderr.splitlines() if l.startswith(("FAIL:", "ERROR:", "Ran ", "OK", "FAILED"))]
    return r.returncode, lines


def main():
    repo, scratch = sys.argv[1], sys.argv[2]
    src = open(os.path.join(repo, "python/y_lang/interpreter.py")).read()
    for name, (old, new) in [("control", (None, None))] + list(BREAKS.items()):
        copy = os.path.join(scratch, name.split()[0], "python")
        shutil.copytree(os.path.join(repo, "python"), copy, ignore=shutil.ignore_patterns("__pycache__"))
        if old is not None:
            if src.count(old) != 1:
                sys.exit(f"{name}: the text to change is not in interpreter.py exactly once")
            with open(os.path.join(copy, "y_lang/interpreter.py"), "w") as f:
                f.write(src.replace(old, new))
        code, lines = run(repo, copy)
        if old is None:
            verdict = "passes" if code == 0 else "FAILS"
        else:
            verdict = "caught" if code else "MISSED"
        print(f"{name}: {verdict}")
        for l in lines:
            print("    " + l.replace(repo, "LOCAL")[:200])
        sys.stdout.flush()


if __name__ == "__main__":
    main()
