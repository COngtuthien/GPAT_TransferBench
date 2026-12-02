# M11 pre-TEST evaluator qualification (owner rulings R1-R7)

Status: **M11_PRETEST_EVALUATOR_QUALIFIED**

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
| `Q15_bootstrap_tests_pass` | PASS |
| `Q16_owner_rulings_bound` | PASS |
| `Q17_r8_backup_independently_verified` | PASS |
| `Q18_report_bound_to_rulings` | PASS |
| `Q13_full_regression_no_new_failures` | PASS |

## Test runs

| Suite | Command | Tests | Exit |
|---|---|---|---|
| bootstrap | `.venv/bin/python -m unittest -v tests.test_m11_bootstrap` | 11 (0 skipped) | 0 |
| closure_verifier | `.venv/bin/python -m unittest -v tests.test_m11_closure_verifier` | 7 (0 skipped) | 0 |
| host_gpat_m8_downstream_bootstrap | `ssh student20261@100.121.84.44 cd ~/workdir/m11_qual/tree2 && env -i HOME=$HOME PATH=/usr/bin:/bin LANG=C.UTF-8 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES= ~/workdir/envs/gpat-m8-downstream/bin/python -B -m unittest -v tests.test_m11_bootstrap` | 11 (0 skipped) | 0 |
| host_gpat_m8_downstream_closure_verifier | `ssh student20261@100.121.84.44 cd ~/workdir/m11_qual/tree2 && env -i HOME=$HOME PATH=/usr/bin:/bin LANG=C.UTF-8 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES= ~/workdir/envs/gpat-m8-downstream/bin/python -B -m unittest -v tests.test_m11_closure_verifier` | 7 (0 skipped) | 0 |
| host_gpat_m8_downstream_inference_cpu | `ssh student20261@100.121.84.44 cd ~/workdir/m11_qual/tree2 && env -i HOME=$HOME PATH=/usr/bin:/bin LANG=C.UTF-8 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES= ~/workdir/envs/gpat-m8-downstream/bin/python -B -m unittest -v tests.test_m11_inference_cpu` | 3 (0 skipped) | 0 |
| host_gpat_m8_downstream_metric_qualification | `ssh student20261@100.121.84.44 cd ~/workdir/m11_qual/tree2 && env -i HOME=$HOME PATH=/usr/bin:/bin LANG=C.UTF-8 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES= ~/workdir/envs/gpat-m8-downstream/bin/python -B -m unittest -v tests.test_m11_metric_qualification` | 41 (0 skipped) | 0 |
| host_gpat_m8_downstream_test_firewall | `ssh student20261@100.121.84.44 cd ~/workdir/m11_qual/tree2 && env -i HOME=$HOME PATH=/usr/bin:/bin LANG=C.UTF-8 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES= ~/workdir/envs/gpat-m8-downstream/bin/python -B -m unittest -v tests.test_m11_test_firewall` | 17 (0 skipped) | 0 |
| inference_cpu | `~/.venvs/gpat-m7-cpu/bin/python -m unittest -v tests.test_m11_inference_cpu` | 3 (0 skipped) | 0 |
| metric_qualification | `.venv/bin/python -m unittest -v tests.test_m11_metric_qualification` | 41 (0 skipped) | 0 |
| test_firewall | `.venv/bin/python -m unittest -v tests.test_m11_test_firewall` | 17 (0 skipped) | 0 |
