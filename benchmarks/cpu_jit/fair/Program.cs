using System.Diagnostics;
using System.Globalization;
using System.Runtime;
using System.Text;

// C# worker for tools/benchmark_cpu_jit_fair.py. The runtime settings (tiered
// compilation and dynamic PGO, or the old harness's tiering-off setting) come
// from the environment the runner sets, so one build serves every C# arm.
//
// Each kernel is warmed for at least WARM_SECONDS and 64 calls and until no
// method has been JIT-compiled for 500 ms (tier-up runs on a background thread
// after a call-counting delay), then timed in ROUNDS rounds of CALLS calls, the
// scheme of examples/cpu_jit_fair_bench.rs. JIT compilations during the timed
// rounds are counted (on every thread); the runner drops a kernel's sample if
// any happened. So that such a count means the kernel's code changed, the
// worker's own timing code is run and compiled at its final tier before the
// first kernel (PrimeHarness), and no output is formatted until every kernel
// has been timed. Buffers a kernel writes are reset before every round,
// outside the timer.
internal static unsafe partial class Program
{
    private const long IntegerN = 250000, FibN = 25, FloatN = 1000000, MemoryN = 262144;
    private const long UnsignedN = 250000, DotN = 262157, LogicalN = 250000, SearchN = 20000;
    private const long StringN = 16384, VecN = 16384, DynamicByteN = 16384, DynamicI64N = 16384, BulkN = 512;

    private static readonly long[] Data = new long[65536], Sorted = new long[65536], Counters = new long[3];
    private static readonly double[] A = new double[65536], B = new double[65536];

    private static void ResetBuffers()
    {
        for (int i = 0; i < Data.Length; i++) Data[i] = (i * 13 + 5) & 1023;
        Array.Clear(Counters);
    }

    private static string HashMemory(long[] data)
    {
        ulong hash = 14695981039346656037UL;
        foreach (long value in data) hash = unchecked((hash ^ (ulong)value) * 1099511628211UL);
        return hash.ToString(CultureInfo.InvariantCulture);
    }

    private static string Json(long v) => "\"" + v.ToString(CultureInfo.InvariantCulture) + "\"";
    private static string Json(ulong v) => "\"" + v.ToString(CultureInfo.InvariantCulture) + "\"";
    private static string Json(double v) => v.ToString("R", CultureInfo.InvariantCulture);

    // Returns the kernel's JSON as a deferred formatter: nothing is formatted until every kernel
    // has been timed, so number-to-text code never runs (or tiers up) beside a timed kernel.
    private static Func<string> Measure<T>(string name, Func<int, T> call, Func<T, string> json,
        double warmSeconds, int rounds, int calls) where T : IEquatable<T>
    {
        var warm = Stopwatch.StartNew();
        int warmCalls = 0;
        int lastCount = JitCount();
        double lastChange = 0;
        bool capped = false;
        while (true)
        {
            call(warmCalls % 64);
            warmCalls++;
            int count = JitCount();
            double now = warm.Elapsed.TotalSeconds;
            if (count != lastCount) { lastCount = count; lastChange = now; }
            if (now >= warmSeconds && warmCalls >= 64 && now - lastChange >= 0.5) break;
            if (now >= 30) { capped = true; break; }
        }
        var roundMs = new double[rounds];
        T[]? first = null;
        var outputs = new T[calls];
        // Compile the worker's own between-round code (clone, compare, reset, clock) before the
        // counted window opens, so a count there means the kernels' code changed.
        var primed = (T[])outputs.Clone();
        if (!primed[0].Equals(outputs[0])) throw new Exception("clone differs");
        ResetBuffers();
        Stopwatch.GetTimestamp();
        int jitBefore = JitCount();
        long allocatedBefore = GC.GetAllocatedBytesForCurrentThread();
        int gen0 = GC.CollectionCount(0), gen1 = GC.CollectionCount(1), gen2 = GC.CollectionCount(2);
        for (int r = 0; r < rounds; r++)
        {
            ResetBuffers();
            long started = Stopwatch.GetTimestamp();
            for (int i = 0; i < calls; i++) outputs[i] = call(i);
            roundMs[r] = (Stopwatch.GetTimestamp() - started) * (1e3 / Stopwatch.Frequency) / calls;
            if (first == null) first = (T[])outputs.Clone();
            else for (int i = 0; i < calls; i++)
                if (!first[i].Equals(outputs[i])) throw new Exception($"{name}: round {r} gave other outputs");
        }
        int jitDuring = JitCount() - jitBefore;
        long allocated = GC.GetAllocatedBytesForCurrentThread() - allocatedBefore;
        int[] collections = [GC.CollectionCount(0) - gen0, GC.CollectionCount(1) - gen1, GC.CollectionCount(2) - gen2];
        long[] counters = (long[])Counters.Clone();
        long[]? memory = name == "indexed_memory" ? (long[])Data.Clone() : null;
        double warmUsed = warm.Elapsed.TotalSeconds;
        T[] kept = first!;
        return () =>
        {
            var sb = new StringBuilder();
            sb.Append("{\"name\":\"").Append(name).Append("\",\"round_ms\":[")
              .Append(string.Join(",", roundMs.Select(x => x.ToString("R", CultureInfo.InvariantCulture))))
              .Append("],\"warm_calls\":").Append(warmCalls)
              .Append(",\"warm_seconds_used\":").Append(warmUsed.ToString("R", CultureInfo.InvariantCulture))
              .Append(",\"warm_capped\":").Append(capped ? "true" : "false")
              .Append(",\"jit_during_timing\":").Append(jitDuring)
              .Append(",\"allocated_bytes\":").Append(allocated)
              .Append(",\"gc_collections\":[").Append(string.Join(",", collections)).Append(']')
              .Append(",\"outputs\":[").Append(string.Join(",", kept.Select(json))).Append(']');
            if (memory != null) sb.Append(",\"memory_hash\":\"").Append(HashMemory(memory)).Append('"');
            if (name == "short_circuit") sb.Append(",\"counters\":[").Append(string.Join(",", counters)).Append(']');
            return sb.Append('}').ToString();
        };
    }

    // Runs the worker's own timing code on a trivial function for each output type, and its
    // per-kernel bookkeeping calls more than the 30 calls after which .NET recompiles a method,
    // so that all of it is compiled at its final tier before the first kernel is warmed.
    private static void PrimeHarness(int rounds, int calls)
    {
        for (int k = 0; k < 3; k++)
        {
            Measure("prime_long", i => (long)i, Json, 0.2, rounds, calls);
            Measure("prime_double", i => (double)i, Json, 0.2, rounds, calls);
            Measure("prime_ulong", i => (ulong)i, Json, 0.2, rounds, calls);
        }
        // .NET counts calls only after a quiet spell with no new code, so keep calling every
        // between-round operation until nothing has been compiled for a full second.
        var quiet = Stopwatch.StartNew();
        int last = JitCount();
        double lastChange = 0;
        while (quiet.Elapsed.TotalSeconds - lastChange < 1.0 && quiet.Elapsed.TotalSeconds < 30)
        {
            for (int k = 0; k < 40; k++)
            {
                PrimeCompare(new long[calls], calls);
                PrimeCompare(new double[calls], calls);
                PrimeCompare(new ulong[calls], calls);
                GC.CollectionCount(0); GC.CollectionCount(1); GC.CollectionCount(2);
                GC.GetAllocatedBytesForCurrentThread();
                Counters.Clone();
                Data.Clone();
                Stopwatch.GetTimestamp();
                ResetBuffers();
            }
            Thread.Sleep(5);
            int now = JitCount();
            if (now != last) { last = now; lastChange = quiet.Elapsed.TotalSeconds; }
        }
    }

    private static void PrimeCompare<T>(T[] values, int calls) where T : IEquatable<T>
    {
        var copy = (T[])values.Clone();
        for (int i = 0; i < calls; i++)
            if (!copy[i].Equals(values[i])) throw new Exception("clone differs");
    }

    private static int JitCount() => (int)System.Runtime.JitInfo.GetCompiledMethodCount(false);

    private static int Main(string[] args)
    {
        try
        {
            if (args.Length != 3) throw new ArgumentException("usage: CSharpFairBench WARM_SECONDS ROUNDS CALLS");
            double warmSeconds = double.Parse(args[0], CultureInfo.InvariantCulture);
            int rounds = int.Parse(args[1], CultureInfo.InvariantCulture), calls = int.Parse(args[2], CultureInfo.InvariantCulture);
            if (!(warmSeconds >= 0) || rounds < 1 || calls < 1) throw new ArgumentOutOfRangeException(nameof(args));
            for (int i = 0; i < A.Length; i++)
            {
                A[i] = ((i * 17 + 3) & 1023) / 1024.0;
                B[i] = ((i * 29 + 7) & 1023) / 2048.0;
                Sorted[i] = i * 3 + 1;
            }
            ResetBuffers();
            PrimeHarness(rounds, calls);
            var results = new List<Func<string>>();
            fixed (long* data = Data, sorted = Sorted, counters = Counters)
            fixed (double* a = A, b = B)
            {
                long* d = data, s = sorted, c = counters;
                double* pa = a, pb = b;
                results.Add(Measure("integer_branch", i => IntegerBranch(IntegerN, 123 + i * 17), Json, warmSeconds, rounds, calls));
                results.Add(Measure("recursive_fib", i => RecursiveFib(FibN + i % 2), Json, warmSeconds, rounds, calls));
                results.Add(Measure("float_recurrence", i => FloatRecurrence(FloatN, 0.5 + i * 0.0001), Json, warmSeconds, rounds, calls));
                results.Add(Measure("indexed_memory", i => IndexedMemory(d, MemoryN, 123 + i * 17), Json, warmSeconds, rounds, calls));
                results.Add(Measure("unsigned_mix", i => UnsignedMix(UnsignedN, unchecked(UnsignedSeed + (ulong)i * 17)), Json, warmSeconds, rounds, calls));
                results.Add(Measure("float_dot", i => FloatDot(pa, pb, DotN, 123 + i * 17), Json, warmSeconds, rounds, calls));
                results.Add(Measure("short_circuit", i => ShortCircuit(c, LogicalN, 123 + i * 17), Json, warmSeconds, rounds, calls));
                results.Add(Measure("binary_search", i => BinarySearch(s, SearchN, 123 + i * 17), Json, warmSeconds, rounds, calls));
                results.Add(Measure("string_scan", i => StringScan(StringN, 123 + i * 17), Json, warmSeconds, rounds, calls));
                results.Add(Measure("vec_scan_append", i => VecScanAppend(VecN, 123 + i * 17), Json, warmSeconds, rounds, calls));
                results.Add(Measure("vec_dynamic_byte", i => VecDynamicByte(DynamicByteN, 123 + i * 17, 1), Json, warmSeconds, rounds, calls));
                results.Add(Measure("vec_dynamic_i64", i => VecDynamicI64(DynamicI64N, 123 + i * 17, 8), Json, warmSeconds, rounds, calls));
                results.Add(Measure("string_bulk_append", i => StringBulkAppend(BulkN, 123 + i * 17), Json, warmSeconds, rounds, calls));
                results.Add(Measure("string_scan_helper", i => StringScanHelper(StringN, 123 + i * 17), Json, warmSeconds, rounds, calls));
                results.Add(Measure("vec_scan_append_helper", i => VecScanAppendHelper(VecN, 123 + i * 17), Json, warmSeconds, rounds, calls));
                results.Add(Measure("string_scan_stringbuilder", i => StringScanStringBuilder(StringN, 123 + i * 17), Json, warmSeconds, rounds, calls));
                results.Add(Measure("string_bulk_append_stringbuilder", i => StringBulkAppendStringBuilder(BulkN, 123 + i * 17), Json, warmSeconds, rounds, calls));
                results.Add(Measure("string_scan_helper_stringbuilder", i => StringScanHelperStringBuilder(StringN, 123 + i * 17), Json, warmSeconds, rounds, calls));
            }
            string Env(string name) => Environment.GetEnvironmentVariable(name) ?? "unset";
            Console.WriteLine("{\"engine\":\"csharp\",\"runtime\":\"" + System.Runtime.InteropServices.RuntimeInformation.FrameworkDescription
                + "\",\"processor_count\":" + Environment.ProcessorCount
                + ",\"server_gc\":" + (GCSettings.IsServerGC ? "true" : "false")
                + ",\"tiered_compilation\":\"" + Env("DOTNET_TieredCompilation") + "\",\"tiered_pgo\":\"" + Env("DOTNET_TieredPGO")
                + "\",\"ready_to_run\":\"" + Env("DOTNET_ReadyToRun")
                + "\",\"warm_seconds\":" + warmSeconds.ToString("R", CultureInfo.InvariantCulture)
                + ",\"rounds\":" + rounds + ",\"calls\":" + calls
                + ",\"results\":[" + string.Join(",", results.Select(r => r())) + "]}");
            return 0;
        }
        catch (Exception error) { Console.Error.WriteLine(error); return 1; }
    }
}
