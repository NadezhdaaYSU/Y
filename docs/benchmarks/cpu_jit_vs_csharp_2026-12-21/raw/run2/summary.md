# Y CPU JIT against C#, each in its normal configuration

Runtimes: {"y_default": "Y, LLVM 23.1.5", "y_pgo": "Y, LLVM 23.1.5", "cs10_pgo": ".NET 10.0.16", "cs10_nopgo": ".NET 10.0.16", "cs11_pgo": ".NET 11.0.1", "cs8_old": ".NET 8.0.34"}
Dropped C# samples: 0

Median over processes of each process's median, ms per call:

| kernel | y_default | y_pgo | cs10_pgo | cs10_nopgo | cs11_pgo | cs8_old |
|---|---:|---:|---:|---:|---:|---:|
| integer_branch | 0.5862 | 0.5841 | 1.0235 | 1.0312 | 1.0213 | 1.0102 |
| recursive_fib | 0.1561 | 0.1536 | 0.2895 | 0.2898 | 0.2898 | 0.2922 |
| float_recurrence | 2.0593 | 1.0814 | 1.0779 | 1.0813 | 1.0810 | 1.0812 |
| indexed_memory | 0.1065 | 0.1063 | 0.1255 | 0.1258 | 0.1261 | 0.1629 |
| unsigned_mix | 0.4500 | 0.4495 | 0.4499 | 0.4503 | 0.4499 | 0.4509 |
| float_dot | 0.0952 | 0.0949 | 0.0954 | 0.0953 | 0.0953 | 0.0953 |
| short_circuit | 1.7915 | 1.7896 | 1.7778 | 1.7694 | 1.7642 | 1.7776 |
| binary_search | 1.4596 | 1.4187 | 1.4140 | 1.4518 | 1.4097 | 1.4080 |
| string_scan | 0.0360 | 0.0368 | 0.0901 | 0.0869 | 0.0900 | 0.0873 |
| vec_scan_append | 0.0604 | 0.0632 | 0.0917 | 0.0880 | 0.0896 | 0.0919 |
| vec_dynamic_byte | 0.0625 | 0.0631 | 0.0901 | 0.0899 | 0.0841 | 0.0896 |
| vec_dynamic_i64 | 0.0371 | 0.0391 | 0.0658 | 0.0638 | 0.0646 | 0.0639 |
| string_bulk_append | 0.0313 | 0.0288 | 0.0752 | 0.0834 | 0.0755 | 0.0884 |
| string_scan_helper | 0.0369 | 0.0359 | 0.0859 | 0.0897 | 0.0906 | 0.0879 |
| vec_scan_append_helper | 0.0603 | 0.0604 | 0.0882 | 0.0900 | 0.0855 | 0.0866 |
| string_scan_stringbuilder |  |  | 0.2519 | 0.2508 | 0.1301 | 0.2542 |
| string_bulk_append_stringbuilder |  |  | 0.2372 | 0.2501 | 0.1309 | 0.2538 |
| string_scan_helper_stringbuilder |  |  | 0.2497 | 0.2650 | 0.1306 | 0.2555 |

Paired ratios C# / Y (above 1: Y faster), median [low, high], Y faster in k of n pairs:

- cs10_pgo/y_pgo/integer_branch: 1.752 [1.740, 1.776], 7/7
- cs10_pgo/y_pgo/recursive_fib: 1.876 [1.848, 2.128], 7/7
- cs10_pgo/y_pgo/float_recurrence: 1.001 [0.989, 1.003], 5/7
- cs10_pgo/y_pgo/indexed_memory: 1.181 [1.161, 1.192], 7/7
- cs10_pgo/y_pgo/unsigned_mix: 1.001 [0.997, 1.002], 6/7
- cs10_pgo/y_pgo/float_dot: 1.006 [0.996, 1.016], 6/7
- cs10_pgo/y_pgo/short_circuit: 0.999 [0.985, 1.025], 3/7
- cs10_pgo/y_pgo/binary_search: 0.992 [0.974, 1.077], 3/7
- cs10_pgo/y_pgo/string_scan: 2.450 [2.283, 2.554], 7/7
- cs10_pgo/y_pgo/vec_scan_append: 1.451 [1.355, 1.475], 7/7
- cs10_pgo/y_pgo/vec_dynamic_byte: 1.423 [1.394, 1.686], 7/7
- cs10_pgo/y_pgo/vec_dynamic_i64: 1.681 [1.621, 1.715], 7/7
- cs10_pgo/y_pgo/string_bulk_append: 2.610 [2.580, 3.464], 7/7
- cs10_pgo/y_pgo/string_scan_helper: 2.385 [2.351, 2.622], 7/7
- cs10_pgo/y_pgo/vec_scan_append_helper: 1.461 [1.438, 1.519], 7/7
- cs10_nopgo/y_default/integer_branch: 1.765 [1.717, 1.827], 7/7
- cs10_nopgo/y_default/recursive_fib: 1.856 [1.846, 1.881], 7/7
- cs10_nopgo/y_default/float_recurrence: 0.526 [0.517, 0.538], 0/7
- cs10_nopgo/y_default/indexed_memory: 1.177 [1.158, 1.188], 7/7
- cs10_nopgo/y_default/unsigned_mix: 1.002 [0.977, 1.026], 4/7
- cs10_nopgo/y_default/float_dot: 1.003 [0.997, 1.016], 6/7
- cs10_nopgo/y_default/short_circuit: 0.989 [0.977, 1.002], 2/7
- cs10_nopgo/y_default/binary_search: 0.993 [0.991, 1.025], 3/7
- cs10_nopgo/y_default/string_scan: 2.416 [2.369, 2.623], 7/7
- cs10_nopgo/y_default/vec_scan_append: 1.463 [1.446, 1.482], 7/7
- cs10_nopgo/y_default/vec_dynamic_byte: 1.448 [1.434, 1.453], 7/7
- cs10_nopgo/y_default/vec_dynamic_i64: 1.719 [1.703, 1.814], 7/7
- cs10_nopgo/y_default/string_bulk_append: 2.668 [2.617, 2.739], 7/7
- cs10_nopgo/y_default/string_scan_helper: 2.435 [2.285, 2.588], 7/7
- cs10_nopgo/y_default/vec_scan_append_helper: 1.493 [1.466, 1.546], 7/7
- cs11_pgo/y_pgo/integer_branch: 1.746 [1.738, 1.795], 7/7
- cs11_pgo/y_pgo/recursive_fib: 1.872 [1.856, 1.946], 7/7
- cs11_pgo/y_pgo/float_recurrence: 1.000 [0.989, 1.017], 3/7
- cs11_pgo/y_pgo/indexed_memory: 1.184 [1.174, 1.557], 7/7
- cs11_pgo/y_pgo/unsigned_mix: 1.002 [0.999, 1.021], 6/7
- cs11_pgo/y_pgo/float_dot: 1.001 [0.999, 1.013], 5/7
- cs11_pgo/y_pgo/short_circuit: 0.994 [0.984, 1.011], 3/7
- cs11_pgo/y_pgo/binary_search: 0.992 [0.984, 1.016], 3/7
- cs11_pgo/y_pgo/string_scan: 2.453 [2.133, 2.497], 7/7
- cs11_pgo/y_pgo/vec_scan_append: 1.431 [1.363, 1.523], 7/7
- cs11_pgo/y_pgo/vec_dynamic_byte: 1.342 [1.296, 1.443], 7/7
- cs11_pgo/y_pgo/vec_dynamic_i64: 1.652 [1.644, 1.763], 7/7
- cs11_pgo/y_pgo/string_bulk_append: 2.638 [2.481, 3.400], 7/7
- cs11_pgo/y_pgo/string_scan_helper: 2.485 [2.288, 2.552], 7/7
- cs11_pgo/y_pgo/vec_scan_append_helper: 1.414 [1.390, 1.590], 7/7
- cs10_pgo/y_default/integer_branch: 1.751 [1.731, 1.770], 7/7
- cs10_pgo/y_default/recursive_fib: 1.857 [1.848, 2.039], 7/7
- cs10_pgo/y_default/float_recurrence: 0.525 [0.518, 0.526], 0/7
- cs10_pgo/y_default/indexed_memory: 1.173 [1.159, 1.180], 7/7
- cs10_pgo/y_default/unsigned_mix: 0.999 [0.977, 1.001], 2/7
- cs10_pgo/y_default/float_dot: 1.004 [0.995, 1.017], 6/7
- cs10_pgo/y_default/short_circuit: 0.997 [0.978, 1.012], 2/7
- cs10_pgo/y_default/binary_search: 0.969 [0.953, 1.057], 2/7
- cs10_pgo/y_default/string_scan: 2.518 [2.345, 2.603], 7/7
- cs10_pgo/y_default/vec_scan_append: 1.515 [1.416, 1.543], 7/7
- cs10_pgo/y_default/vec_dynamic_byte: 1.441 [1.394, 1.720], 7/7
- cs10_pgo/y_default/vec_dynamic_i64: 1.771 [1.710, 1.801], 7/7
- cs10_pgo/y_default/string_bulk_append: 2.384 [2.346, 3.192], 7/7
- cs10_pgo/y_default/string_scan_helper: 2.312 [2.302, 2.556], 7/7
- cs10_pgo/y_default/vec_scan_append_helper: 1.463 [1.441, 1.519], 7/7
- cs8_old/y_pgo/integer_branch: 1.733 [1.717, 1.774], 7/7
- cs8_old/y_pgo/recursive_fib: 1.870 [1.846, 1.982], 7/7
- cs8_old/y_pgo/float_recurrence: 1.001 [0.989, 1.014], 5/7
- cs8_old/y_pgo/indexed_memory: 1.526 [1.500, 1.539], 7/7
- cs8_old/y_pgo/unsigned_mix: 1.002 [1.000, 1.014], 7/7
- cs8_old/y_pgo/float_dot: 1.002 [0.999, 1.006], 5/7
- cs8_old/y_pgo/short_circuit: 1.000 [0.993, 1.007], 3/7
- cs8_old/y_pgo/binary_search: 0.987 [0.977, 1.017], 2/7
- cs8_old/y_pgo/string_scan: 2.364 [2.330, 2.431], 7/7
- cs8_old/y_pgo/vec_scan_append: 1.453 [1.414, 1.509], 7/7
- cs8_old/y_pgo/vec_dynamic_byte: 1.423 [1.378, 1.490], 7/7
- cs8_old/y_pgo/vec_dynamic_i64: 1.635 [1.618, 1.679], 7/7
- cs8_old/y_pgo/string_bulk_append: 3.075 [2.973, 3.244], 7/7
- cs8_old/y_pgo/string_scan_helper: 2.397 [2.349, 2.512], 7/7
- cs8_old/y_pgo/vec_scan_append_helper: 1.435 [1.432, 1.511], 7/7
