| Break | Check | What it breaks | Caught by |
| :--- | :--- | :--- | :--- |
| X1 | cargo | x11: no program counts as calling the GUI surface | `only_a_program_that_draws_links_libx11`, `static_refuses_what_it_cannot_link` |
| X2 | cargo | x11: a program that draws nothing is linked -lX11 (as before) | `only_a_program_that_draws_links_libx11`, `static_executables_need_no_shared_library` |
| X3 | cargo | x11: a program that draws nothing gets the real GUI surface without libX11 | `only_a_program_that_draws_links_libx11`, `static_executables_need_no_shared_library`, `the_bare_invocation_still_works` |
| X4 | cargo | x11: get_recording_state is left off the GUI list | `only_a_program_that_draws_links_libx11`, `static_refuses_what_it_cannot_link`, `the_gui_list_is_the_headers_gui_surface` |
| S1 | cargo | static: -static is not passed to clang | `static_executables_need_no_shared_library` |
| S2 | cargo | static: a program calling the GUI surface is not refused (it falls back to the stubs) | `static_refuses_what_it_cannot_link` |
| S3 | cargo | static: accepted beside backends that write no executable | `static_refuses_what_it_cannot_link` |
| S4 | cargo | static: --jit does not refuse it | `cli_refuses_wrong_entry_abi_and_conflicting_flags`, `static_refuses_what_it_cannot_link` |
| S5 | cargo | static: not a known option | `every_real_flag_still_compiles`, `static_executables_need_no_shared_library`, `static_refuses_what_it_cannot_link` |
| P1 | cargo | portable: the exact GEMM asks this machine for VNNI again | `portable_modules_ask_for_no_cpu_feature` |
| P2 | cargo | portable: the target's AVX-512 is set after the bodies (the fast path is lost everywhere) | `portable_modules_ask_for_no_cpu_feature` |
| P3 | cargo | portable: --portable leaves AVX-512 on | `portable_modules_ask_for_no_cpu_feature` |
| K1 | package | package: the solver is built for this machine's CPU | `CHECK FAILED: AVX outside glibc's CPU-dispatched functions` |
| K2 | package | package: the solver is linked dynamically | `CHECK FAILED: bvblast has a dynamic section`, `CHECK FAILED: bvblast has a program interpreter`, `CHECK FAILED: cdcl has a dynamic section`, `CHECK FAILED: cdcl has a program interpreter`, `CHECK FAILED: lrat_check has a dynamic section`, `CHECK FAILED: lrat_check has a program interpreter` |
| K3 | scan | scan: AVX outside glibc's dispatched copies is listed but not failed | `scan exit 0` |
| K4 | scan | scan: every function counts as one of glibc's dispatched copies | `scan exit 0` |
| F1 | portfolio | proofs: off is ignored, every copy writes its proof | `the_portfolio_answers_with_the_winners_own_files`, `the_portfolio_takes_the_first_answer_and_stops_the_rest` |
| F2 | portfolio | proofs: the raw copy keeps its proof when proofs are off | `the_portfolio_takes_the_first_answer_and_stops_the_rest` |
| F3 | portfolio | proofs: winner.txt names a proof file that was never written | `the_portfolio_answers_with_the_winners_own_files`, `the_portfolio_takes_the_first_answer_and_stops_the_rest` |
| F4 | portfolio | proofs: an unknown value counts as on | `the_portfolio_takes_the_first_answer_and_stops_the_rest` |
| F5 | portfolio | proofs: off by default | `the_portfolio_answers_with_the_winners_own_files`, `the_portfolio_takes_the_first_answer_and_stops_the_rest` |
| F6 | portfolio | command: proofs left on | `the_portfolio_takes_the_first_answer_and_stops_the_rest` |
| F7 | portfolio | command: the temporary folder is left behind | `the_portfolio_takes_the_first_answer_and_stops_the_rest` |
| F8 | portfolio | command: exits with the portfolio's code instead of 0 | `the_portfolio_takes_the_first_answer_and_stops_the_rest` |
| F9 | portfolio | command: a missing cdcl is not noticed (the answer is unknown, not an error) | `the_portfolio_takes_the_first_answer_and_stops_the_rest` |

25 of 25 caught.
