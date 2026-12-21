# Y CPU JIT against C#, each in its normal configuration

Runtimes: {"y_default": "Y, LLVM 23.1.5", "y_pgo": "Y, LLVM 23.1.5", "cs10_pgo": ".NET 10.0.16", "cs10_nopgo": ".NET 10.0.16", "cs11_pgo": ".NET 11.0.1", "cs8_old": ".NET 8.0.34"}
Dropped C# samples: 56

Median over processes of each process's median, ms per call:

| kernel | y_default | y_pgo | cs10_pgo | cs10_nopgo | cs11_pgo | cs8_old |
|---|---:|---:|---:|---:|---:|---:|
| integer_branch | 0.5866 | 0.5868 |  | 1.0112 |  | 1.0413 |
| recursive_fib | 0.1562 | 0.1549 |  | 0.2898 |  | 0.2896 |
| float_recurrence | 2.0606 | 1.0824 |  | 1.0815 |  | 1.0801 |
| indexed_memory | 0.1081 | 0.1076 | 0.1260 | 0.1263 | 0.1262 | 0.1631 |
| unsigned_mix | 0.4506 | 0.4499 |  | 0.4503 |  | 0.4502 |
| float_dot | 0.0954 | 0.0954 | 0.0955 | 0.0957 | 0.0953 | 0.0954 |
| short_circuit | 1.7903 | 1.7802 | 1.7782 | 1.7686 | 1.7829 | 1.7803 |
| binary_search | 1.4559 | 1.4291 | 1.4018 | 1.4521 | 1.4001 | 1.4536 |
| string_scan | 0.0361 | 0.0370 | 0.0864 | 0.0883 | 0.0902 | 0.0935 |
| vec_scan_append | 0.0603 | 0.0633 | 0.0925 | 0.0877 | 0.0866 | 0.0922 |
| vec_dynamic_byte | 0.0628 | 0.0633 | 0.0905 | 0.0866 | 0.0871 | 0.0872 |
| vec_dynamic_i64 | 0.0374 | 0.0392 | 0.0645 | 0.0638 | 0.0635 | 0.0643 |
| string_bulk_append | 0.0314 | 0.0288 | 0.0758 | 0.0881 | 0.0768 | 0.0871 |
| string_scan_helper | 0.0370 | 0.0363 | 0.0921 | 0.0862 | 0.0907 | 0.0878 |
| vec_scan_append_helper | 0.0605 | 0.0605 | 0.0925 | 0.0884 | 0.0906 | 0.0882 |
| string_scan_stringbuilder |  |  | 0.2492 | 0.2623 | 0.1356 | 0.2606 |
| string_bulk_append_stringbuilder |  |  | 0.2351 | 0.2543 | 0.1346 | 0.2570 |
| string_scan_helper_stringbuilder |  |  | 0.2470 | 0.2514 | 0.1267 | 0.2578 |

Paired ratios C# / Y (above 1: Y faster), median [low, high], Y faster in k of n pairs:

- cs10_pgo/y_pgo/indexed_memory: 1.176 [1.145, 1.191], 7/7
- cs10_pgo/y_pgo/float_dot: 1.001 [0.983, 1.017], 4/7
- cs10_pgo/y_pgo/short_circuit: 0.995 [0.973, 1.014], 2/7
- cs10_pgo/y_pgo/binary_search: 0.989 [0.956, 1.058], 2/7
- cs10_pgo/y_pgo/string_scan: 2.356 [2.293, 2.502], 7/7
- cs10_pgo/y_pgo/vec_scan_append: 1.457 [1.371, 1.488], 7/7
- cs10_pgo/y_pgo/vec_dynamic_byte: 1.425 [1.362, 1.473], 7/7
- cs10_pgo/y_pgo/vec_dynamic_i64: 1.646 [1.620, 1.772], 7/7
- cs10_pgo/y_pgo/string_bulk_append: 2.616 [2.594, 3.469], 7/7
- cs10_pgo/y_pgo/string_scan_helper: 2.554 [2.358, 3.120], 7/7
- cs10_pgo/y_pgo/vec_scan_append_helper: 1.529 [1.482, 1.666], 7/7
- cs10_nopgo/y_default/integer_branch: 1.728 [1.716, 1.752], 7/7
- cs10_nopgo/y_default/recursive_fib: 1.860 [1.849, 1.884], 7/7
- cs10_nopgo/y_default/float_recurrence: 0.525 [0.520, 0.534], 0/7
- cs10_nopgo/y_default/indexed_memory: 1.168 [1.152, 1.191], 7/7
- cs10_nopgo/y_default/unsigned_mix: 1.002 [0.982, 1.016], 4/7
- cs10_nopgo/y_default/float_dot: 1.004 [0.993, 1.012], 6/7
- cs10_nopgo/y_default/short_circuit: 0.990 [0.982, 1.010], 1/7
- cs10_nopgo/y_default/binary_search: 0.995 [0.974, 1.026], 3/7
- cs10_nopgo/y_default/string_scan: 2.446 [2.333, 2.567], 7/7
- cs10_nopgo/y_default/vec_scan_append: 1.462 [1.438, 1.557], 7/7
- cs10_nopgo/y_default/vec_dynamic_byte: 1.381 [1.362, 1.391], 7/7
- cs10_nopgo/y_default/vec_dynamic_i64: 1.721 [1.701, 1.819], 7/7
- cs10_nopgo/y_default/string_bulk_append: 2.823 [2.657, 2.899], 7/7
- cs10_nopgo/y_default/string_scan_helper: 2.303 [2.171, 2.393], 7/7
- cs10_nopgo/y_default/vec_scan_append_helper: 1.465 [1.450, 1.483], 7/7
- cs11_pgo/y_pgo/indexed_memory: 1.180 [1.157, 1.207], 7/7
- cs11_pgo/y_pgo/float_dot: 1.000 [0.981, 1.008], 4/7
- cs11_pgo/y_pgo/short_circuit: 1.002 [0.975, 1.040], 4/7
- cs11_pgo/y_pgo/binary_search: 0.978 [0.957, 0.992], 0/7
- cs11_pgo/y_pgo/string_scan: 2.456 [2.125, 2.512], 7/7
- cs11_pgo/y_pgo/vec_scan_append: 1.370 [1.338, 1.669], 7/7
- cs11_pgo/y_pgo/vec_dynamic_byte: 1.375 [1.313, 1.431], 7/7
- cs11_pgo/y_pgo/vec_dynamic_i64: 1.619 [1.592, 1.628], 7/7
- cs11_pgo/y_pgo/string_bulk_append: 2.667 [2.312, 3.384], 7/7
- cs11_pgo/y_pgo/string_scan_helper: 2.488 [2.217, 2.706], 7/7
- cs11_pgo/y_pgo/vec_scan_append_helper: 1.497 [1.389, 1.532], 7/7
- cs10_pgo/y_default/indexed_memory: 1.170 [1.150, 1.189], 7/7
- cs10_pgo/y_default/float_dot: 1.001 [0.995, 1.017], 4/7
- cs10_pgo/y_default/short_circuit: 0.993 [0.973, 1.005], 1/7
- cs10_pgo/y_default/binary_search: 0.974 [0.947, 1.045], 2/7
- cs10_pgo/y_default/string_scan: 2.402 [2.365, 2.589], 7/7
- cs10_pgo/y_default/vec_scan_append: 1.531 [1.448, 1.578], 7/7
- cs10_pgo/y_default/vec_dynamic_byte: 1.440 [1.375, 1.473], 7/7
- cs10_pgo/y_default/vec_dynamic_i64: 1.749 [1.692, 1.861], 7/7
- cs10_pgo/y_default/string_bulk_append: 2.411 [2.367, 3.168], 7/7
- cs10_pgo/y_default/string_scan_helper: 2.510 [2.327, 3.097], 7/7
- cs10_pgo/y_default/vec_scan_append_helper: 1.527 [1.480, 1.666], 7/7
- cs8_old/y_pgo/integer_branch: 1.778 [1.707, 1.786], 7/7
- cs8_old/y_pgo/recursive_fib: 1.874 [1.789, 2.018], 7/7
- cs8_old/y_pgo/float_recurrence: 1.000 [0.980, 1.003], 2/7
- cs8_old/y_pgo/indexed_memory: 1.514 [1.491, 1.543], 7/7
- cs8_old/y_pgo/unsigned_mix: 1.002 [0.985, 1.015], 5/7
- cs8_old/y_pgo/float_dot: 1.000 [0.985, 1.006], 4/7
- cs8_old/y_pgo/short_circuit: 0.998 [0.985, 1.006], 1/7
- cs8_old/y_pgo/binary_search: 1.015 [1.000, 1.021], 7/7
- cs8_old/y_pgo/string_scan: 2.511 [2.445, 2.560], 7/7
- cs8_old/y_pgo/vec_scan_append: 1.457 [1.398, 1.550], 7/7
- cs8_old/y_pgo/vec_dynamic_byte: 1.377 [1.361, 1.383], 7/7
- cs8_old/y_pgo/vec_dynamic_i64: 1.635 [1.606, 1.669], 7/7
- cs8_old/y_pgo/string_bulk_append: 3.014 [2.958, 3.044], 7/7
- cs8_old/y_pgo/string_scan_helper: 2.430 [2.332, 2.450], 7/7
- cs8_old/y_pgo/vec_scan_append_helper: 1.457 [1.428, 1.500], 7/7
