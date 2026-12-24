"""The two scripts behind Y's float functions (manual 8.5) check themselves.

`tools/float_math/constants.py` proves the error bounds of the fast paths in
`src/stdlib/math.ysu` with exact fractions and says whether the tables and
polynomials there are the ones it proves them for.
`tools/float_math/oracle.py` computes the reference results that
`tests/float_math.rs` runs through every backend, with mpmath. A changed
digit in either file fails here.
"""
import pathlib
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "tools" / "float_math"

try:
    import mpmath  # noqa: F401
except ImportError:
    mpmath = None


def run(script, root=ROOT):
    return subprocess.run(
        [sys.executable, "-B", str(root / "tools" / "float_math" / script)], capture_output=True, text=True, timeout=300
    )


@unittest.skipUnless(mpmath, "mpmath, which computes the float functions' tables, is not installed")
class FloatMathTables(unittest.TestCase):
    def copy(self):
        """The scripts and what they check, in a folder of its own."""
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = pathlib.Path(tmp.name)
        for rel in ("tools/float_math/constants.py", "tools/float_math/oracle.py", "src/stdlib/math.ysu",
                    "tests/fixtures/float_math_oracle.txt"):
            (root / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(ROOT / rel, root / rel)
        return root

    def test_the_constants_are_the_ones_the_bounds_are_proved_for(self):
        r = run("constants.py")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("the blocks in math.ysu are what this script writes", r.stdout)

    def test_a_changed_constant_is_seen(self):
        root = self.copy()
        source = root / "src/stdlib/math.ysu"
        text = source.read_text()
        at = text.index("fn __y_eb_exp() -> U64 {")
        digit = next(i for i in range(at + 30, len(text)) if text[i] in "123456789")
        source.write_text(text[:digit] + str(int(text[digit]) - 1) + text[digit + 1:])
        r = run("constants.py", root)
        self.assertNotEqual(r.returncode, 0, r.stdout)

    def test_the_reference_results_are_mpmath_s(self):
        r = run("oracle.py")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("8429 results", r.stdout)

    def test_a_changed_result_is_seen(self):
        root = self.copy()
        table = root / "tests/fixtures/float_math_oracle.txt"
        lines = table.read_text().split("\n")
        at = next(i for i, l in enumerate(lines) if l.startswith("exp 64 407d259beed9525a"))
        lines[at] = lines[at][:-1] + ("0" if lines[at][-1] != "0" else "1")
        table.write_text("\n".join(lines))
        self.assertNotEqual(run("oracle.py", root).returncode, 0)


if __name__ == "__main__":
    unittest.main()
