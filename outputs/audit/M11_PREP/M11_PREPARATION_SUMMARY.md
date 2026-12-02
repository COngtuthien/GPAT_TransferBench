# M11 previous-work TEST evaluation — preparation summary

Status: **M11_TEST_EVALUATOR_QUALIFIED_AUTHORITY_PENDING**

Branch `m6-baselines`. The work started at `aba6909`, the M10 closure commit (origin in sync). TEST stayed sealed throughout: no TEST manifest row, face, label, count or prediction was read. No DINOv3, no GPAT.

## Evidence

- **M10 closure.** Independently verified: `M10_CLOSURE_INDEPENDENTLY_VERIFIED`, 24/24 runs, global gates 12/12. All 960 VAL epoch files were re-scored, and fresh host listings equal the committed ones (`outputs/audit/M11_PREP/M10_CLOSURE_VERIFICATION.json`).
- **Frozen inputs.** `configs/amendments/m11_previous_work_test_evaluation_inputs.yaml` (sha256 `0fce8f6e4e5d334d2bd81692256ee5f208f24b0e7b0be9290fa4fe57ca8a31ce`), re-derived byte-identically by `tools/m11_freeze_evaluation_inputs.py --check`.
- **Evaluator qualification.** `M11_TEST_EVALUATOR_QUALIFIED`, 14/14 gates (`outputs/audit/M11_PREP/M11_TEST_EVALUATOR_QUALIFICATION.json`).
- **VAL replay through the TEST path.** `VAL_REPLAY_BITWISE_IDENTICAL_24_OF_24`: 0 logit mismatches across 24 x 3121 frames. The independent output audit is PASS 24/24. The report dry run produced 10 tables and 10 figures (VAL, non-scientific).
- **Banks.** `ALL_21_BANKS_UNCHANGED` (full pixel verification through the frozen reader).
- **Checkpoints.** 24/24 re-hashed equal to the frozen values after all replays (`all_match` = True); 1074782472 bytes in total.
- **Tests.** The M11 suites ran 64 tests, all passing (laptop `.venv` and `gpat-m7-cpu`; repeated in the host `gpat-m8-downstream` env). The full suite ran 2762 tests: 74 failing ids, identical to the M10 Q16 baseline, so there are 0 new failures.
- **TEST authority.** DRAFT only: `configs/amendments/m11_previous_work_test_evaluation_authority.DRAFT.yaml` (sha256 `5fbd8599a2c0616b75cfdeee209cf6998f40e6574093655f85aa05530e0cc875`); the ACTIVE file does not exist.

## Frozen detectors (inputs to the single TEST evaluation each)

| Group | Track | Seed | Epoch | Frozen VAL threshold (hex) | Checkpoint file SHA256 |
|---|---|---|---|---|---|
| E00 | binary | 42 | 26 | `0x1.913f1865e0c2ap-2` (0.391842) | `80c4b4d89fa96df017102c6672ef7a54edab2963cbeda8ba9dc4c59ef63fb7ce` |
| E01 | A_FAIR_COMMON_IDENTITY_FREE | 42 | 14 | `0x1.fc402ab98f9dfp-2` (0.496339) | `d2f31c851e1ac01690cb402089d73f2a99bd26644eb5b30b52d361c0814a1c1a` |
| E02 | A_FAIR_COMMON_IDENTITY_FREE | 42 | 25 | `0x1.81808d197ef62p-2` (0.376467) | `d34fe395e152591110a814cc29506a3190840279008e6fe45e380d214d36a65d` |
| E03 | A_FAIR_COMMON_IDENTITY_FREE | 42 | 21 | `0x1.b8c752d1e2d5ap-1` (0.860896) | `d9e85196b9fc0e24dda6055f6a3c0a077b3c8215f40d269a656c98c225bd779e` |
| E04 | A_FAIR_COMMON_IDENTITY_FREE | 42 | 16 | `0x1.53e842c472868p-1` (0.663881) | `ddc0879a17ebf7b092d2c1b12673a9220b21c1601f6294676371d16ea4e491d4` |
| E05 | A_FAIR_COMMON_IDENTITY_FREE | 42 | 19 | `0x1.361f08a2fd6acp-2` (0.302853) | `854ac18327654421a05ffa72f30a200279df3d90b6babcaeed7d9abc6c935943` |
| E06b | B_NATIVE_FULL_SECONDARY | 42 | 27 | `0x1.65f06a9385712p-1` (0.6991) | `7fc0a5030903aea20964cbcdedabf30701c3c47c82f4b94e06348de22eb1f4e3` |
| E06c | A_FAIR_COMMON_IDENTITY_FREE | 42 | 10 | `0x1.1cb2e11e50c9ep-1` (0.556052) | `8e07c736e8aa01d7fbfa112068924f0a8b8d272f3350fa638f4112ede4784efc` |
| E00 | binary | 1337 | 18 | `0x1.a8747d73d60bep-1` (0.829014) | `014b6354d19a4433c9303e308a3ae883c5d6f1851283a2bcc9f4fa966ad5c240` |
| E01 | A_FAIR_COMMON_IDENTITY_FREE | 1337 | 14 | `0x1.54cd553be3766p-1` (0.665629) | `7e0b712fc4025dd7fc40888153072bcf67c031a0ca26863103765060c80e9121` |
| E02 | A_FAIR_COMMON_IDENTITY_FREE | 1337 | 27 | `0x1.30d7f4ec3eee8p-1` (0.595398) | `fb64e4f2b4f72a753d35ee8ac8a59733f6d391185877b9329f27ae74983ea0d6` |
| E03 | A_FAIR_COMMON_IDENTITY_FREE | 1337 | 8 | `0x1.5d97c9c7e50fcp-1` (0.682799) | `31332047ad008a0429bfd45de95e4990da424d5d9869cb9a4587274cde3edf0e` |
| E04 | A_FAIR_COMMON_IDENTITY_FREE | 1337 | 18 | `0x1.f37813bc8979ap-1` (0.975525) | `1ee6ada46ea6e45eca5acbe2e8ab3b21b00e8964ff019e2227346f19ba6fddf5` |
| E05 | A_FAIR_COMMON_IDENTITY_FREE | 1337 | 9 | `0x1.f7a4aaf07535dp-1` (0.983678) | `124fa5c3f1f76125d3f186495045f90540c0a3577810e59b6e1839c88df69d20` |
| E06b | B_NATIVE_FULL_SECONDARY | 1337 | 7 | `0x1.4426e78b523e3p-1` (0.633109) | `923c498404ae06c2368ca2247a612fa1fe1efe00ef0c7c1a7fedbe64e07e5050` |
| E06c | A_FAIR_COMMON_IDENTITY_FREE | 1337 | 17 | `0x1.1a3e2e68fd0cep-1` (0.551256) | `597e2d0ed0e6d288341bb01f84ba75f9e49f6eacb4a085bd87bb2ebfb008b8cd` |
| E00 | binary | 2026 | 23 | `0x1.b97f7b5fc9a38p-1` (0.862301) | `af72df62e1ece416329c40de27b15f6bbee43d64c23f0b43d2a74c31acf907e1` |
| E01 | A_FAIR_COMMON_IDENTITY_FREE | 2026 | 8 | `0x1.47d149f0e1008p-1` (0.640269) | `47fe1051427212c3268a813d84fd4c0051073dec36ed1d6d9c1aec18060b6440` |
| E02 | A_FAIR_COMMON_IDENTITY_FREE | 2026 | 30 | `0x1.d0f9b5107ff6ep-1` (0.908155) | `ad82c9a74aa4f268619b703162bccf510df634a453e927f3976cddcda315fe34` |
| E03 | A_FAIR_COMMON_IDENTITY_FREE | 2026 | 22 | `0x1.809d6d6a8bf8ep-2` (0.375601) | `687c2cbbc68f2346626d50590cb2ec864fad99acf170b87bfb83092b36a25865` |
| E04 | A_FAIR_COMMON_IDENTITY_FREE | 2026 | 10 | `0x1.65b94127d70bdp-1` (0.698679) | `3d7c379a69c11d2266137aa31c2ea3eb56043d4efe580960968a0ebb30df6f31` |
| E05 | A_FAIR_COMMON_IDENTITY_FREE | 2026 | 16 | `0x1.89eacb4383fabp-1` (0.769369) | `84f9199f7dc96575a0c7927f656dd52c181caa315603049024f12ae1ef97c75c` |
| E06b | B_NATIVE_FULL_SECONDARY | 2026 | 22 | `0x1.7e950f29ff90ap-1` (0.747231) | `a6366025e978d1d089adb38376ebe52a7dfe1721cab88f31066f2d180c969b82` |
| E06c | A_FAIR_COMMON_IDENTITY_FREE | 2026 | 20 | `0x1.885bbe1b37850p-2` (0.383162) | `77075c824aa962466f55fb09299e09ccbd9e16f7972d172ec6a97d3e82c756d4` |

## Backup

There is **no independent backup**. Each of the 24 checkpoints exists as a single copy at `/media/ext_data/student20261_gpat_m10_detectors/<G>/seed_<S>/detector/` on the GPU-host HDD (UUID 608647d2). The files are mode 0664 inside 0700 run directories, owned by student20261.

The procedure is `tools/m11_checkpoint_backup.py`:
- `plan` re-hashes the sources read-only (done).
- `copy --dest DIR --owner-ruling R8` copies to an empty directory on a different physical device, re-hashes every copy and the sources, and writes `BACKUP_MANIFEST.json`.

No destination has been authorized (owner ruling R8), so nothing was copied.

## Reproduction

```
# M10 closure verification (host collect, read-only; laptop build)
ssh HOST "cd /tmp && CUDA_VISIBLE_DEVICES= ~/workdir/envs/gpat-m8-downstream/bin/python -I -B - collect --out ~/workdir/m11_prep/m10_closure_collect.json" < tools/m11_m10_closure_verifier.py
.venv/bin/python tools/m11_m10_closure_verifier.py build --collected outputs/audit/M11_PREP/host/m10_closure_collect.json
python3 tools/m11_freeze_evaluation_inputs.py --check
# VAL replay qualification (host; scratch clone at aba6909 + M11 files): outputs/audit/M11_PREP/host/val_replay_final.sh
ssh HOST "cd /tmp && ~/workdir/envs/gpat-m8-downstream/bin/python -I -B - --replay-root ~/workdir/m11_qual/val_replay_final --out <json>" < tools/m11_val_replay_compare.py
python tools/m11_test_output_auditor.py --split VAL --runs-root ~/workdir/m11_qual/val_replay_final --out <json>
python tools/m11_test_report.py --split VAL --runs-root ~/workdir/m11_qual/val_replay_final --out <dir>
python tools/m11_bank_recheck.py --out <json>          # host
python3 tools/m11_checkpoint_backup.py plan --host HOST --out <json>
.venv/bin/python -m unittest tests.test_m11_metric_qualification tests.test_m11_test_firewall tests.test_m11_closure_verifier
~/.venvs/gpat-m7-cpu/bin/python -m unittest tests.test_m11_inference_cpu
.venv/bin/python tools/m11_qualification_record.py && .venv/bin/python tools/m11_test_authority_draft.py --check
```

Host scratch outputs (VAL only, non-scientific) are kept under `~/workdir/m11_qual/`. They are the scratch tree, `val_replay`, `val_replay_final`, report try1/try2, and the bank recheck. Nothing was written under any M10, bank or TEST root.
