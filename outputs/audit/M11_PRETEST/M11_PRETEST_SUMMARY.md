# M11 pre-TEST: owner rulings R1–R7, R2 bootstrap qualification, R8 backup, FINAL_DRAFT authority

Status: **M11_PRETEST_RULINGS_QUALIFIED_BACKUP_VERIFIED_AUTHORITY_PENDING**

TEST was not opened and no TEST inference ran. R9 is inactive. No DINOv3, no GPAT.

## Governance

- Owner rulings: `configs/amendments/m11_test_owner_rulings.yaml` (sha256 `80b9c38f8248c8bbbe73a4cb127b21a92f674ec3839430b4558cab1e0cba41c6`), committed and pushed at `136254d` before any code change.
- Inventory: `configs/amendments/m11_previous_work_test_evaluation_inputs.yaml`, sha256 `0fce8f6e4e5d334d2bd81692256ee5f208f24b0e7b0be9290fa4fe57ca8a31ce`. Unchanged; `--check` re-derives it.
- Earlier DRAFT: `configs/amendments/m11_previous_work_test_evaluation_authority.DRAFT.yaml` (`5fbd8599a2c0616b75cfdeee209cf6998f40e6574093655f85aa05530e0cc875`). Unchanged and now historical.
- FINAL_DRAFT: `configs/amendments/m11_previous_work_test_evaluation_authority.FINAL_DRAFT.yaml` (`bfed2e4a48b28d97bbe47d45f0ab324f6dddb76ce558370c3ac8b8d680de20a9`). Status FINAL_DRAFT_NOT_ACTIVE; every `authorizes` flag is false.

## Evidence

- **M10 closure.** Fresh independent re-verification: `M10_CLOSURE_INDEPENDENTLY_VERIFIED` (24/24) (`outputs/audit/M11_PRETEST/M10_CLOSURE_VERIFICATION.json`).
- **Qualification.** `M11_PRETEST_EVALUATOR_QUALIFIED`, 18/18 gates (`outputs/audit/M11_PRETEST/M11_TEST_EVALUATOR_QUALIFICATION.json`).
- **VAL replay of the final source.** `VAL_REPLAY_BITWISE_IDENTICAL_24_OF_24`. The independent auditor gave PASS for 24/24 runs plus the report gates {'B01_replicates_rederived': True, 'B02_ci_rederived': True, 'B03_cross_track_appendix': True, 'B04_tables_equal_runs': True}.
- **Banks.** `ALL_21_BANK_MANIFESTS_UNCHANGED` (manifest-level hashes plus the 7 family-closure hashes; no per-image re-read).
- **Checkpoints.** 24/24 equal to the frozen SHA256 after the copy and the replays (`all_match` = True).
- **Tests.** M11 suites: 79 tests on the laptop and 79 in the host `gpat-m8-downstream` env; all pass. Full suite: 2777 tests, 74 failing ids, identical to the M10 Q16 baseline (0 new).

## R8 backup

- **Status:** `R8_BACKUP_VERIFIED`.
- **Destination:** `/home/cong/GPAT_TransferBench_checkpoint_backup/m10_selected_checkpoints` on /dev/nvme0n1p7 (UUID c8424159-6288-4427-a678-66df78f61bbb, WD PC SN740 SDDPMQD-1T00-1101 241034410500 nvme, host cong-ThinkBook-16-G7-AHP).
- **Source:** /dev/sda2 (UUID 608647d2-9cb0-45b0-b999-73c080ba909b, One Touch w/PW 00000000NT1E2FB3 usb, host nd-System-Product-Name).
- **Files:** 24; 1074782472 bytes in total; every scp exit code 0; sources unchanged (True).
- **Manifest:** `outputs/audit/M11_PRETEST/r8_backup/BACKUP_MANIFEST.json` (sha256 `2babb928b56c4bc5a88e97d1914761bb88cef4db46aecf7681c42c55c702ab1a`), independently verified by `tools/m11_backup_verifier.py` (`outputs/audit/M11_PRETEST/R8_BACKUP_VERIFICATION.json`).

## R9 prerequisites (not done)

- Owner activation decision.
- A clean exec clone at the activation commit.
- Checkpoint hashes re-verified immediately before the first evaluation.
- GPU free-memory floor, and no concurrent detector process at launch.
