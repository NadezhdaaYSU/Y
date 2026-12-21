# Y CPU JIT against C#, each in its normal configuration

Runtimes: {"cs10_pgo": ".NET 10.0.16"}
Dropped C# samples: 16

Median over processes of each process's median, ms per call:

| kernel | cs10_pgo |
|---|---:|
| integer_branch |  |
| recursive_fib |  |
| float_recurrence | 1.0801 |
| indexed_memory |  |
| unsigned_mix |  |
| float_dot |  |
| short_circuit | 1.7979 |
| binary_search |  |
| string_scan |  |
| vec_scan_append |  |
| vec_dynamic_byte |  |
| vec_dynamic_i64 |  |
| string_bulk_append |  |
| string_scan_helper |  |
| vec_scan_append_helper |  |
| string_scan_stringbuilder |  |
| string_bulk_append_stringbuilder |  |
| string_scan_helper_stringbuilder |  |

Paired ratios C# / Y (above 1: Y faster), median [low, high], Y faster in k of n pairs:

