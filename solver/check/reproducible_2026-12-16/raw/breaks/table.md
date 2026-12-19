| id | what it breaks | verdict | failed | run |
| --- | --- | --- | --- | --- |
| RP1 | rules: thread_idx_x is no longer named as launch-shape dependent (still refused as unknown) | caught | refusals | 2 |
| RP2 | rules: a buffer the kernel writes may be indexed by anything | caught | refusals | 1 |
| RP3 | rules: a thread index, loop variable or @min_len parameter may be assigned | caught | kernel stops*, refusals | 1 |
| RP4 | rules: recursion is not refused | caught | refusals | 1 |
| RP5 | rules: a drift_add_to buffer may also be stored to | caught | refusals | 3 |
| RP6 | rules: a buffer the kernel writes may be read at another thread's index | caught | kernel stops*, refusals | 1 |
| RP7 | rules: a float literal on its own is taken as an F64 | caught | refusals | 1 |
| RP8 | rules: a function a kernel calls may print | caught | refusals | 1 |
| RP10 | rules: an F32 and an F64 in one operation are accepted | caught | kernel stops*, refusals | 1 |
| RP11 | rules: an integer and a float in one operation are accepted | caught | kernel stops*, refusals | 1 |
| RP12 | rules: @min_len up to 2^62 (a length times 8 overflows) | caught | kernel stops*, refusals | 1 |
| RP13 | rules: a thread index may be held in any integer type | missed | - | 1 |
| RP14 | rules: @reproducible inside a module is not refused | caught | kernel stops*, refusals | 1 |
| RP15 | rules: any literal @min_len is accepted | caught | refusals | 1 |
| RP16 | rules: a loop may count in any integer type | caught | refusals | 2 |
| RL1 | LLVM reader: fast, contract, reassoc and afn pass | caught | kernel stops*, LLVM reader | 1 |
| RL2 | LLVM reader: any callee passes | caught | kernel stops*, LLVM reader | 1 |
| RL3 | LLVM reader: frem and atomicrmw pass | caught | kernel stops*, LLVM reader | 1 |
| RL4 | LLVM reader: inline assembly passes | caught | LLVM reader | 2 |
| RQ1 | PTX reader: .approx, .ftz and .full pass | caught | PTX reader | 2 |
| RQ2 | PTX reader: float add/sub/mul/div without .rn pass | caught | PTX reader | 1 |
| RQ3 | PTX reader: float mad, min, max and abs pass | caught | kernel stops*, PTX reader | 1 |
| RQ4 | PTX reader: %clock and %globaltimer pass | caught | kernel stops*, PTX reader | 1 |
| RQ5 | PTX reader: ld.shared and ld.local pass | caught | kernel stops*, PTX reader | 1 |
| RQ6 | PTX reader: every atomic passes | caught | kernel stops*, PTX reader | 1 |
| RQ7 | PTX reader: any call passes | caught | PTX reader | 1 |
| LX1 | LLVM: an F32 operation beside a literal runs in F64 | caught | host record, oracle, LLVM reader | 1 |
| LX2 | LLVM: a returned NaN keeps its bits | caught | NaN | 1 |
| LX3 | LLVM: f32_to_bits/f64_to_bits of a NaN keeps its bits | caught | NaN | 2 |
| LX4 | LLVM: the F32 NaN is 0x7FC00001 | caught | host record, kernel stops*, NaN, oracle | 1 |
| LX5 | LLVM: F64 infinity counts as a NaN | caught | host record, oracle | 1 |
| LX6 | LLVM: MXCSR is not checked | caught | MXCSR, kernel stops* | 1 |
| LX7 | LLVM: MXCSR check sees FTZ only (not DAZ or the rounding mode) | caught | MXCSR | 1 |
| LX8 | LLVM: the emitted code is not read back | missed | - | 2 |
| LX9 | LLVM: a @reproducible kernel is not refused | caught | refusals | 1 |
| LX10 | LLVM: the rules are not checked | caught | refusals | 1 |
| LX11 | LLVM: no function is emitted as @reproducible | caught | MXCSR, host record, NaN, oracle, LLVM reader | 1 |
| PX1 | PTX: F32/F64 add without .rn under @reproducible | caught | kernel record, kernel stops*, NaN, oracle, refusals, PTX reader, negative twin | 1 |
| PX2 | PTX: float division by the backend's default (div.approx/div.full for F32) under @reproducible | caught | kernel record, kernel stops*, oracle, PTX reader, negative twin | 1 |
| PX3 | PTX: a * b + c fused into one fma under @reproducible | caught | kernel record, kernel stops*, oracle, PTX reader, negative twin | 1 |
| PX4 | PTX: a stored NaN keeps its bits | caught | kernel stops*, NaN | 1 |
| PX5 | PTX: an inlined function's returned NaN keeps its bits | caught | NaN | 1 |
| PX6 | PTX: f32_to_bits of a NaN keeps its bits | caught | kernel stops*, negative twin | 1 |
| PX7 | PTX: the F32 NaN has its sign bit set | caught | NaN, oracle, negative twin | 1 |
| PX8 | PTX: every number, not every NaN, becomes the NaN | caught | no return, kernel record, kernel stops*, NaN, oracle, negative twin | 1 |
| PX9 | PTX: float != is the ordered setp.ne (false for a NaN) | caught | NaN !=, oracle, negative twin | 1 |
| PX10 | PTX: a launch with y or z of 2 passes the launch check | caught | kernel stops | 2 |
| PX11 | PTX: up to 2^32 threads pass the launch check (global_thread_id wraps) | caught | kernel stops | 2 |
| PX12 | PTX: the index equal to @min_len passes | caught | kernel stops, launch child | 2 |
| PX13 | PTX: the index compared signed (a negative index passes) | caught | kernel stops | 2 |
| PX14 | PTX: a negative @min_len parameter passes the length check | caught | kernel stops | 2 |
| PX15 | PTX: buffers that share memory are not checked | caught | kernel stops | 2 |
| PX16 | PTX: an input sharing memory with an output passes (only two outputs are checked) | caught | kernel stops | 2 |
| PX17 | PTX: the exact sum's representation chosen by this machine's measured costs | caught | costs | 2 |
| PX18 | PTX: a @reproducible kernel's F32 literals written in decimal for ptxas to round | missed | - | 2 |
| PX19 | PTX: an inlined @reproducible function keeps the calling kernel's float rules | does not build | - | 1 |
| PX20 | PTX: the emitted code is not read back | missed | - | 2 |
| PX22 | PTX: the index stop's message says 1 to N | caught | kernel record, kernel stops* | 1 |
| PX23 | PTX: the rules' refusals are dropped (refused kernels are skipped without a word) | caught | refusals | 1 |
| PX24 | PTX: a buffer of literal length 0 is checked for sharing memory too | caught | kernel stops | 3 |
| PX25 | control: a type annotation only (changes nothing) | missed | - | 1 |
| RR1 | record: a changed source reruns | caught | host record, kernel stops* | 1 |
| RR2 | record: a changed input reruns | caught | kernel record, kernel stops* | 1 |
| RR3 | record: a host run's output compared by length only | caught | host record | 1 |
| RR4 | record: a host run's exit status not compared | caught | host record | 1 |
| RR5 | record: a kernel's output buffers compared by length only | caught | kernel record | 1 |
| RR6 | record: a recorded stop that does not happen now is the same | caught | kernel record | 1 |
| RR7 | record: --block on a rerun is ignored | caught | kernel record, kernel stops* | 1 |
| RR8 | record: --jit/--native on a rerun is ignored | caught | host record | 1 |
| RR9 | record: a rerun that differs exits 0 | caught | host record, kernel record, kernel stops* | 1 |
| RR10 | record: a buffer shorter than its @min_len is accepted | caught | kernel record, kernel stops* | 1 |
| RR11 | record: drift_add_to's accumulator may start from a file | caught | kernel record, kernel stops* | 1 |
| RR12 | record: paths written from the root (absolute) | caught | host record, kernel record, file names | 1 |
| RR13 | record: the machine's name is recorded | caught | host record, kernel record, kernel stops* | 1 |
| RR14 | record: every launch failure is recorded as a stop | caught | launch child | 2 |
| RR16 | record: the --jit child's compiler output is not held back | caught | host record, kernel stops*, file names | 1 |
| RR18 | record: the launch child reads its files from the current folder | caught | kernel record, kernel stops* | 1 |
| MN1 | CLI: --emit-coprocessor, --emit-zk-ptx and --target=r1cs accept @reproducible | caught | kernel stops*, backends | 1 |
| CX1 | --emit-cpu accepts @reproducible | caught | backends | 1 |
| NX1 | --emit-native accepts @reproducible | caught | backends | 3 |
| PA1 | parser: @reproducible given twice is accepted | caught | kernel stops*, refusals | 1 |
| PA2 | parser: @reproducible on a function with other attributes (@safe, @unsafe, ...) is dropped | caught | refusals | 1 |
| PA3 | parser: @reproducible on a plain fn is dropped | caught | MXCSR, no return, host record, kernel record, kernel stops*, NaN, file names, backends, oracle, refusals, LLVM reader, PTX reader | 1 |
| MJ1 | JSON: each byte of a non-ASCII character read as a character of its own | caught | file names, mini_json unit tests | 1 |
| MJ2 | JSON: \u escapes read as the letter u | caught | kernel stops*, file names, mini_json unit tests | 1 |
| BR1 | build.rs: the sources always said not to differ from the commit | caught | host record, kernel stops* | 1 |
| PX19b | PTX: an inlined @reproducible function keeps the calling kernel's float rules | caught | NaN | 2 |
| FT1 | PTX: every thread prints and stops on a launch-wide failure | caught | kernel stops | 2 |
| FT2 | PTX: the first thread leaves and every other thread reports | caught | kernel stops | 2 |
| FT3 | PTX: only %tid.x picks the reporting thread (several report in a 2-D launch) | caught | kernel stops | 2 |
| FT4 | PTX: every thread reports a launch that is not one-dimensional | caught | kernel stops | 2 |
| DS1 | PTX: the @ZeroDrift checks of a @reproducible kernel are a bare trap again | caught | kernel record, kernel stops, refusals, grid sum, costs | 2 |
| DS2 | PTX: a @ZeroDrift stop names line 0 | caught | kernel stops | 2 |
| DS3 | PTX: an accumulator that was not zero gives the out-of-range message | caught | kernel stops | 2 |
| DS4 | PTX: a total wider than 64 bits is not checked | caught | drift stops (zero_drift_grid_sum) | 2 |
| RQ8 | PTX reader: trap passes | caught | PTX reader | 2 |
| DS1T | PTX: the @ZeroDrift checks are a bare trap and the reader lets trap pass (DS1 and RQ8 together) | caught | kernel stops, PTX reader | 2 |
| VR1 | PTX: a module that can stop keeps its card's floor (6.3 on sm_75: ptxas refuses `.noreturn`) | caught | old targets (ptx_target_features) | 3 |
| VR2 | PTX: a module that can stop declares 6.3 at least | caught | old targets (ptx_target_features) | 3 |
| VR3 | PTX: every sm_75 module declares 6.4, one that cannot stop too | caught | old targets (ptx_target_features), old-target floors (ptx_target_features) | 3 |
| LT1 | PTX: a @reproducible kernel's literal halfway between two F32s rounds up, not to the even one | caught | literal | 3 |
| SP1 | LLVM: @reproducible callers call the checking entry (one check per call again) | caught | MXCSR | 4 |
| SP2 | LLVM: plain callers call the unchecked body too | caught | MXCSR | 4 |
| SP3 | LLVM: the entry does not check MXCSR | caught | MXCSR | 4 |
| SP4 | LLVM reader: a call of a body `NAME.rp` is refused | caught | MXCSR, literal, no return, host record, NaN, oracle, refusals, LLVM reader | 4 |
| SP5 | LLVM reader: a call of any `NAME.rp` passes | caught | LLVM reader | 4 |
| SP6 | LLVM: under -g the functions are split too | caught | MXCSR | 4 |
| SP7 | LLVM: the body `NAME.rp` is an external symbol | caught | MXCSR | 4 |
| NR1 | rerun: a fact recorded then and not now is left out of "what differs" | caught | host record | 5 |

\* run 1 only: the driver crash described in the record also failed this test; every break
whose only failing test was this one was run again in run 2.

109 breaks, 103 caught
