#!/usr/bin/env python3
"""breaks_table.py RUN1 [RUN2 ...]: a Markdown table of every deliberate
break from the results.json of each run, the last run's verdict winning for
a break run again. Columns: id, what it breaks, verdict, which tests failed
(or "-"), the run that gave the verdict."""
import json
import sys

runs = [json.load(open(p)) for p in sys.argv[1:]]
final = {}
order = []
for n, run in enumerate(runs, 1):
    for r in run:
        if r["id"] not in final:
            order.append(r["id"])
        final[r["id"]] = (r, n)
short = {
    "refusals_name_what_is_not_reproducible_next_to_accepted_twins": "refusals",
    "backends_that_do_not_compile_reproducible_code_refuse_it_by_name": "backends",
    "every_backend_gives_the_oracles_bits": "oracle",
    "the_same_code_without_reproducible_gives_other_bits": "negative twin",
    "a_nan_leaving_reproducible_code_has_one_bit_pattern": "NaN",
    "a_function_that_ends_without_return_gives_0_everywhere": "no return",
    "a_cpu_mode_that_changes_float_results_stops_the_function": "MXCSR",
    "the_exact_sums_representation_does_not_follow_measured_costs": "costs",
    "the_exact_grid_sum_is_the_same_for_every_launch_shape": "grid sum",
    "a_kernel_stops_on_what_would_make_its_result_differ": "kernel stops",
    "a_host_record_reruns_with_the_same_bits_on_every_backend": "host record",
    "a_kernel_record_reruns_with_the_same_bits_at_other_block_sizes": "kernel record",
    "the_ptx_reader_refuses_instructions_that_could_change_a_result": "PTX reader",
    "the_llvm_reader_refuses_instructions_that_could_change_a_result": "LLVM reader",
    "a_float_not_equal_is_true_for_a_nan_on_the_gpu_as_on_the_cpu": "NaN !=",
    "a_record_with_unusual_file_names_reruns": "file names",
    "only_a_y_stop_is_taken_as_the_runs_result": "launch child",
    "a_float_literal_is_its_f64_then_the_operands_type_on_every_backend": "literal",
    "a_kernel_that_can_stop_assembles_on_every_old_target": "old targets (ptx_target_features)",
    "old_targets_refuse_tensor_core_gemms_and_keep_what_they_can_run": "old-target floors (ptx_target_features)",
    "programs_stop_in_every_launch_shape_or_in_none": "drift stops (zero_drift_grid_sum)",
}
print("| id | what it breaks | verdict | failed | run |")
print("| --- | --- | --- | --- | --- |")
for bid in order:
    r, n = final[bid]
    if not r["built"]:
        v = "does not build"
    else:
        v = "caught" if r["caught"] else "missed"
    failed = [short.get(t, t) for t in r["failed"]]
    # Run 1 met a driver crash in a_kernel_stops_on_what_would_make_its_result_differ
    # (see the record): there its failure may be the crash, not the break.
    if n == 1:
        failed = [f + "*" if f == "kernel stops" else f for f in failed]
    if r.get("unit"):
        failed += ["mini_json unit tests"]
    what = r["what"].replace("|", "\\|")
    print(f"| {bid} | {what} | {v} | {', '.join(failed) or '-'} | {n} |")
caught = sum(1 for r, _ in final.values() if r["built"] and r["caught"])
print()
print("\\* run 1 only: the driver crash described in the record also failed this test; every break")
print("whose only failing test was this one was run again in run 2.")
print()
print(f"{len(final)} breaks, {caught} caught")
