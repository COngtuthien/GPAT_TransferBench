# M11 TEST evaluator qualification

Status: **M11_TEST_EVALUATOR_QUALIFIED**

Synthetic fixtures and authorized non-TEST evidence only. TEST was never accessed.

| Gate | Result |
|---|---|
| `Q01_m10_closure_independently_verified` | PASS |
| `Q02_inputs_frozen_and_rederived` | PASS |
| `Q03_metric_fixture_tests_pass` | PASS |
| `Q04_firewall_negative_tests_pass` | PASS |
| `Q05_cpu_inference_path_tests_pass` | PASS |
| `Q06_closure_verifier_tests_pass` | PASS |
| `Q07_val_replay_bitwise_24` | PASS |
| `Q08_replay_used_this_source` | PASS |
| `Q09_independent_output_audit_val_replay` | PASS |
| `Q10_report_dry_run_tables_and_figures` | PASS |
| `Q11_source_checkpoints_unchanged` | PASS |
| `Q12_no_active_test_authority` | PASS |
| `Q14_all_21_banks_unchanged` | PASS |
| `Q13_full_regression_no_new_failures` | PASS |

## Test runs

| Suite | Command | Tests | Exit |
|---|---|---|---|
| closure_verifier | `.venv/bin/python -m unittest -v tests.test_m11_closure_verifier` | 7 (0 skipped) | 0 |
| inference_cpu | `~/.venvs/gpat-m7-cpu/bin/python -m unittest -v tests.test_m11_inference_cpu` | 3 (0 skipped) | 0 |
| metric_qualification | `.venv/bin/python -m unittest -v tests.test_m11_metric_qualification` | 39 (0 skipped) | 0 |
| test_firewall | `.venv/bin/python -m unittest -v tests.test_m11_test_firewall` | 15 (0 skipped) | 0 |
