using System.Diagnostics;
using System.Runtime.CompilerServices;
using System.Text;

// Probe: the benchmark's own kernels (Kernels.cs, Helpers.cs, copied unchanged),
// plus string kernels that call ToString() once before scanning, timed after a
// warmup long enough for tiered compilation and dynamic PGO to reach Tier1.
// The runtime settings come from the environment, so one build serves both arms.
internal static unsafe partial class Program
{
    // Same work as StringScan, but the scan reads a string, not the StringBuilder.
    [MethodImpl(MethodImplOptions.NoInlining)]
    private static long StringScanToString(long n, long seed)
    {
        var builder = new StringBuilder();
        for (long i = 0; i < n; i++) builder.Append(((i + seed) & 7) < 3 ? 'A' : 'z');
        string text = builder.ToString();
        long sum = 0;
        for (long pass = 0; pass < 8; pass++)
            for (long i = 0; i < text.Length; i++)
            {
                long index = i;
                if ((i & 127) == 0) index = -1;
                else if ((i & 127) == 1) index = text.Length;
                long value = index < 0 || index >= text.Length ? 0 : text[(int)index];
                sum += value * ((i & 7) + 1);
            }
        return sum;
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private static long StringBulkAppendToString(long n, long seed)
    {
        var builder = new StringBuilder();
        var chunk = new StringBuilder();
        for (long i = 0; i < 32; i++) chunk.Append(((i + seed) & 7) < 3 ? 'A' : 'z');
        for (long i = 0; i < n; i++) builder.Append(chunk);
        string text = builder.ToString();
        long sum = 0;
        for (long pass = 0; pass < 8; pass++)
            for (long i = 0; i < text.Length; i++)
            {
                long index = i;
                if ((i & 127) == 0) index = -1;
                else if ((i & 127) == 1) index = text.Length;
                long value = index < 0 || index >= text.Length ? 0 : text[(int)index];
                sum += value * ((i & 7) + 1);
            }
        return sum + text.Length;
    }

    private static int Main(string[] args)
    {
        double warmSeconds = double.Parse(args[0], System.Globalization.CultureInfo.InvariantCulture);
        int rounds = int.Parse(args[1]), calls = 32;
        long[] data = new long[65536];
        for (int i = 0; i < data.Length; i++) data[i] = (i * 13 + 5) & 1023;
        double[] a = new double[65536], b = new double[65536];
        long[] sorted = new long[65536], counters = new long[3];
        for (int i = 0; i < a.Length; i++)
        {
            a[i] = ((i * 17 + 3) & 1023) / 1024.0;
            b[i] = ((i * 29 + 7) & 1023) / 2048.0;
            sorted[i] = i * 3 + 1;
        }
        fixed (long* dp = data, sp = sorted, cp = counters)
        fixed (double* ap = a, bp = b)
        {
            long* d = dp, s = sp, c = cp; double* pa = ap, pb = bp;
            var kernels = new (string, Func<int, double>)[] {
                ("integer_branch", i => IntegerBranch(250000, 123 + i * 17)),
                ("recursive_fib", i => RecursiveFib(25 + i % 2)),
                ("float_recurrence", i => FloatRecurrence(1000000, 0.5 + i * 0.0001)),
                ("indexed_memory", i => IndexedMemory(d, 262144, 123 + i * 17)),
                ("unsigned_mix", i => (double)UnsignedMix(250000, unchecked(UnsignedSeed + (ulong)i * 17))),
                ("float_dot", i => FloatDot(pa, pb, 262157, 123 + i * 17)),
                ("short_circuit", i => ShortCircuit(c, 250000, 123 + i * 17)),
                ("binary_search", i => BinarySearch(s, 20000, 123 + i * 17)),
                ("string_scan", i => StringScan(16384, 123 + i * 17)),
                ("string_scan_tostring", i => StringScanToString(16384, 123 + i * 17)),
                ("vec_scan_append", i => VecScanAppend(16384, 123 + i * 17)),
                ("vec_dynamic_byte", i => VecDynamicByte(16384, 123 + i * 17, 1)),
                ("vec_dynamic_i64", i => VecDynamicI64(16384, 123 + i * 17, 8)),
                ("string_bulk_append", i => StringBulkAppend(512, 123 + i * 17)),
                ("string_bulk_append_tostring", i => StringBulkAppendToString(512, 123 + i * 17)),
                ("string_scan_helper", i => StringScanHelper(16384, 123 + i * 17)),
                ("vec_scan_append_helper", i => VecScanAppendHelper(16384, 123 + i * 17)),
            };
            // The ToString variants must give the same answers as the originals.
            for (int i = 0; i < 4; i++)
            {
                if (StringScan(16384, 123 + i * 17) != StringScanToString(16384, 123 + i * 17)) throw new Exception("string_scan differs");
                if (StringBulkAppend(512, 123 + i * 17) != StringBulkAppendToString(512, 123 + i * 17)) throw new Exception("string_bulk_append differs");
            }
            Console.WriteLine($"runtime {System.Runtime.InteropServices.RuntimeInformation.FrameworkDescription}");
            Console.WriteLine($"tiered {Environment.GetEnvironmentVariable("DOTNET_TieredCompilation") ?? "default"} pgo {Environment.GetEnvironmentVariable("DOTNET_TieredPGO") ?? "default"} r2r {Environment.GetEnvironmentVariable("DOTNET_ReadyToRun") ?? "default"}");
            foreach (var (name, kernel) in kernels)
            {
                // Warm by time: tier-up needs 30 calls, a 100 ms delay and a background compile.
                var warm = Stopwatch.StartNew();
                int w = 0;
                double check = 0;
                while (warm.Elapsed.TotalSeconds < warmSeconds || w < 64) { check += kernel(w % 64); w++; }
                var times = new double[rounds];
                long jitBefore = System.Runtime.JitInfo.GetCompiledMethodCount(false);
                for (int r = 0; r < rounds; r++)
                {
                    long t0 = Stopwatch.GetTimestamp();
                    for (int i = 0; i < calls; i++) check += kernel(i);
                    times[r] = (Stopwatch.GetTimestamp() - t0) * (1e9 / Stopwatch.Frequency) / calls / 1e6;
                }
                long jitDuring = System.Runtime.JitInfo.GetCompiledMethodCount(false) - jitBefore;
                Array.Sort(times);
                Console.WriteLine($"{name} min_ms {times[0]:F6} median_ms {times[rounds / 2]:F6} warm_calls {w} jit_during_timing {jitDuring} check {check:R}");
            }
        }
        return 0;
    }
}
