// The kernels of ../Program.cs and ../Program.Helpers.cs, copied unchanged except that
// StringScan, StringBulkAppend and StringScanHelper build in a StringBuilder and then scan
// the string one ToString() call makes, as C# code normally reads text; the old versions,
// which index the StringBuilder, follow under *StringBuilder names.
using System.Diagnostics;
using System.Reflection;
using System.Runtime.CompilerServices;
using System.Text.Json;
using System.Text;

// These method boundaries correspond to Y's host function-pointer calls.
// Pointer indexing matches Y's unchecked GlobalMemory access.
internal static unsafe partial class Program
{
    private const ulong UnsignedSeed = 0xfedcba9876543210UL;
    [MethodImpl(MethodImplOptions.NoInlining)]
    private static long IntegerBranch(long n, long seed)
    {
        long x = seed, sum = 0;
        for (long i = 0; i < n; i++)
        {
            x = x * 48271 % 2147483647;
            if ((x & 7) < 3) sum += x;
            else sum -= x;
        }
        return sum;
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private static long RecursiveFib(long n)
    {
        if (n < 2) return n;
        return RecursiveFib(n - 1) + RecursiveFib(n - 2);
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private static double FloatRecurrence(long n, double seed)
    {
        double x = seed;
        for (long i = 0; i < n; i++)
        {
            x = x * 1.000001 + 0.0000003;
            if (x > 2.0) x -= 1.9999;
        }
        return x;
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private static long IndexedMemory(long* data, long n, long seed)
    {
        long sum = 0;
        for (long i = 0; i < n; i++)
        {
            long index = (i * 17 + seed) & 65535;
            long value = (data[index] * 3 + 7) & 65535;
            data[index] = value;
            sum += value;
        }
        return sum;
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private static ulong UnsignedMix(long n, ulong seed)
    {
        ulong x = seed;
        for (long i = 0; i < n; i++)
        {
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            x *= 2685821657736338717UL;
            x = (x << 13) | (x >> 51);
        }
        return x;
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private static double FloatDot(double* a, double* b, long n, long seed)
    {
        double sum = 0;
        for (long i = 0; i < n; i++)
        {
            long index = (i + seed) & 65535;
            sum += a[index] * b[index];
        }
        return sum;
    }

    private static bool BumpIf(long* counters, long value)
    {
        counters[0]++;
        return (value & 7) < 3;
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private static long ShortCircuit(long* counters, long n, long seed)
    {
        long x = seed, sum = 0;
        for (long i = 0; i < n; i++)
        {
            x = x * 48271 % 2147483647;
            if (((x & 1) == 0) && BumpIf(counters, x))
            {
                counters[1]++;
                sum += x;
            }
            if (((x & 3) == 3) || BumpIf(counters, x))
            {
                counters[2]++;
                sum -= x;
            }
        }
        return sum;
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private static long BinarySearch(long* data, long n, long seed)
    {
        long x = seed, sum = 0;
        for (long i = 0; i < n; i++)
        {
            x = x * 48271 % 2147483647;
            long target = x % 196608;
            long lower = 0, upper = 65535, found = -1;
            while (lower <= upper)
            {
                long middle = (lower + upper) / 2;
                long value = data[middle];
                if (value == target) { found = middle; break; }
                else if (value < target) lower = middle + 1;
                else upper = middle - 1;
            }
            sum += found;
        }
        return sum;
    }

    // ASCII makes code-unit and Y byte values equal. Invalid reads return zero.
    [MethodImpl(MethodImplOptions.NoInlining)]
    private static long StringScan(long n, long seed)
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
    private static long VecScanAppend(long n, long seed)
    {
        var values = new List<byte>();
        for (long i = 0; i < n; i++) values.Add(((i + seed) & 7) < 3 ? (byte)'A' : (byte)'z');
        long sum = 0;
        for (long pass = 0; pass < 8; pass++)
            for (long i = 0; i < values.Count; i++)
            {
                long index = i;
                if ((i & 127) == 0) index = -1;
                else if ((i & 127) == 1) index = values.Count;
                long value = index < 0 || index >= values.Count ? 0 : values[(int)index];
                sum += value * ((i & 7) + 1);
            }
        return sum;
    }


    [MethodImpl(MethodImplOptions.NoInlining)]
    private static long VecDynamicByte(long n, long seed, int elementSize)
    {
        if (elementSize != sizeof(byte)) throw new ArgumentOutOfRangeException(nameof(elementSize));
        var values = new List<byte>();
        for (long i = 0; i < n; i++) values.Add(((i + seed) & 7) < 3 ? (byte)'A' : (byte)'z');
        long sum = 0;
        for (long pass = 0; pass < 8; pass++)
            for (long i = 0; i < values.Count; i++)
            {
                long index = i;
                if ((i & 127) == 0) index = -1;
                else if ((i & 127) == 1) index = values.Count;
                long value = index < 0 || index >= values.Count ? 0 : values[(int)index];
                sum += value * ((i & 7) + 1);
            }
        return sum + values.Count;
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private static long VecDynamicI64(long n, long seed, int elementSize)
    {
        if (elementSize != sizeof(long)) throw new ArgumentOutOfRangeException(nameof(elementSize));
        var values = new List<long>();
        for (long i = 0; i < n; i++)
            values.Add(((i * 7919 + seed) & 2147483647) + ((i * 17 + seed) & 65535) * 4294967296);
        long sum = 0;
        for (long pass = 0; pass < 8; pass++)
            for (long i = 0; i < values.Count; i++) sum += values[(int)i] * ((i & 7) + 1);
        return sum + values.Count;
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private static long StringBulkAppend(long n, long seed)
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


    // Ordinary scalar helpers use the default .NET inlining policy.
    private static bool ScanHelperUpper(long index, long seed) => ((index + seed) & 7) < 3;
    private static long ScanHelperWeight(long index) => (index & 7) + 1;

    // ASCII makes code-unit and Y byte values equal. Invalid reads return zero.
    [MethodImpl(MethodImplOptions.NoInlining)]
    private static long StringScanHelper(long n, long seed)
    {
        var builder = new StringBuilder();
        for (long i = 0; i < n; i++) builder.Append(ScanHelperUpper(i, seed) ? 'A' : 'z');
        string text = builder.ToString();
        long sum = 0;
        for (long pass = 0; pass < 8; pass++)
            for (long i = 0; i < text.Length; i++)
            {
                long index = i;
                if ((i & 127) == 0) index = -1;
                else if ((i & 127) == 1) index = text.Length;
                long value = index < 0 || index >= text.Length ? 0 : text[(int)index];
                sum += value * ScanHelperWeight(i);
            }
        return sum;
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private static long VecScanAppendHelper(long n, long seed)
    {
        var values = new List<byte>();
        for (long i = 0; i < n; i++) values.Add(ScanHelperUpper(i, seed) ? (byte)'A' : (byte)'z');
        long sum = 0;
        for (long pass = 0; pass < 8; pass++)
            for (long i = 0; i < values.Count; i++)
            {
                long index = i;
                if ((i & 127) == 0) index = -1;
                else if ((i & 127) == 1) index = values.Count;
                long value = index < 0 || index >= values.Count ? 0 : values[(int)index];
                sum += value * ScanHelperWeight(i);
            }
        return sum;
    }



    // The benchmark's original string kernels, which index the StringBuilder itself
    // (each text[i] walks back through its chunks). Kept as C#-only rows.
    // ASCII makes code-unit and Y byte values equal. Invalid reads return zero.
    [MethodImpl(MethodImplOptions.NoInlining)]
    private static long StringScanStringBuilder(long n, long seed)
    {
        var text = new StringBuilder();
        for (long i = 0; i < n; i++) text.Append(((i + seed) & 7) < 3 ? 'A' : 'z');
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
    private static long StringBulkAppendStringBuilder(long n, long seed)
    {
        var text = new StringBuilder();
        var chunk = new StringBuilder();
        for (long i = 0; i < 32; i++) chunk.Append(((i + seed) & 7) < 3 ? 'A' : 'z');
        for (long i = 0; i < n; i++) text.Append(chunk);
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
    // ASCII makes code-unit and Y byte values equal. Invalid reads return zero.
    [MethodImpl(MethodImplOptions.NoInlining)]
    private static long StringScanHelperStringBuilder(long n, long seed)
    {
        var text = new StringBuilder();
        for (long i = 0; i < n; i++) text.Append(ScanHelperUpper(i, seed) ? 'A' : 'z');
        long sum = 0;
        for (long pass = 0; pass < 8; pass++)
            for (long i = 0; i < text.Length; i++)
            {
                long index = i;
                if ((i & 127) == 0) index = -1;
                else if ((i & 127) == 1) index = text.Length;
                long value = index < 0 || index >= text.Length ? 0 : text[(int)index];
                sum += value * ScanHelperWeight(i);
            }
        return sum;
    }

}
