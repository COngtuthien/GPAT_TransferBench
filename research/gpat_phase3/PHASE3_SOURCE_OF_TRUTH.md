# PHASE3_SOURCE_OF_TRUTH — GPAT Research Phase 3A + 3B

Status label for everything produced here: **POST_TEST_EXPLORATORY_TRAIN_ONLY**.
Written 2026-12-06, after the protocol freeze and before any real-data outcome was inspected.

## 1. Repository identity

| Item | Value |
|---|---|
| Repository | `COngtuthien/GPAT_TransferBench` |
| Branch | `m6-baselines` (working tree clean at start) |
| HEAD at start | `c08a8ceb69d9dad84e5afd1d29b781d1eb534d14` (docs(report): record visual QA for the complexity chapter revision) |
| Pre-TEST design boundary | `1af2c32368a8e2cec23bcf8bfe8bed104197525a` |
| Research host clone used read-only | `~/workdir/GPAT_TransferBench` at `18ba00e` (clean) |

**Identity check.** `methods/gpat/*`, `configs/frozen/*` and `configs/methods/gpat_b0.yaml` are byte-identical at three commits:
- `18ba00e`, the host clone;
- `1af2c32`, the pre-TEST boundary;
- `c08a8ce`, HEAD.

`git diff --stat` between each pair is empty. The 13 production files imported read-only are pinned in `configs/expected_production_hashes.json` and verified at every import.

The host and the workstation have byte-identical `split_v1.parquet`, `m2_sample_accounting.parquet` and `inventory.parquet`.

## 2. Authorities read (SHA-256 and last commit touching the file)

| SHA-256 | Last commit | File |
|---|---|---|
| f7d23716…489e | 1823aba | docs/spec/GPAT_TransferBench_v1_0_Frozen_Specification_2026.docx (frozen spec; `spec_sha256` in every frozen config) |
| 57b37f09…3203 | d59b9a3 | configs/amendments/gpat_a10_m7_contract_resolution.yaml (A10) |
| db13b2c0…4825 | 5f04912 | configs/amendments/gpat_m7b_owner_clarifications.yaml |
| b61555a2…8e70 | c9a12e1 | configs/amendments/gpat_m7c2a_implementation_resolution.yaml |
| f89a9120…2717 | cff688d | configs/amendments/gpat_m7c3_gpu_runtime_resolution.yaml |
| a712ca49…82f7 | 6cf271e | configs/amendments/gpat_m7c4_runner_resolution.yaml |
| 4dc8a838…99e0a7 | 058e976 | configs/amendments/gpat_m7d1_amp_retry_resolution.yaml |
| 06845ac7…6958 | bec9331 | configs/amendments/gpat_m12_design_freeze.DRAFT.yaml (**DRAFT_PENDING_OWNER_APPROVAL; not activated**) |
| 0e13d120…8ec7 | bec9331 | configs/amendments/gpat_future_evaluation_authority.DRAFT.yaml (**DRAFT; not activated**) |
| 7227c1bd…0885 | 112506b | configs/frozen/data_v1.yaml |
| 265b7575…9e9e | d92239b | configs/frozen/preprocess_v1.yaml |
| 9dc04ede…7499 | d0111c3 | configs/frozen/split_v1.yaml |
| 3755a479…c0d | 112506b | configs/frozen/attack_map_v1.yaml |
| d9b02214…9d9d | f0d54b7 | configs/frozen/fair_track_v1.yaml |
| 0a268d2c…d6a | 1823aba | configs/methods/gpat_b0.yaml |
| 09bd7a96…55e5 | 33955b0 | methods/gpat/wavelet.py |
| 838cc6ba…dfa5 | 33955b0 | methods/gpat/composition.py |
| 01b4d0c9…f0a | 33955b0 | methods/gpat/highpass.py |
| d5358f7c…80 | 33955b0 | methods/gpat/spectral.py |
| a151013c…a2ca | 33955b0 | methods/gpat/losses.py |
| c75c36d4…b1 | cff688d | methods/gpat/teacher_preprocess.py |
| 8645d7bb…017 | 4466e12 | methods/gpat/runtime_contract.py |
| 26d0e531…16c28 | 6cf271e | methods/gpat/runner_data.py |
| 2954f7fa…096 | c9a12e1 | outputs/audit/M7C2A_GPAT_CPU_QUALIFICATION.json |
| 1d3d67fb…ceff | 33955b0 | outputs/audit/M7C2B_GPAT_STATIC_CORE.json |
| 5737aa8b…bb27 | cff688d | outputs/audit/M7C3_GPAT_GPU_QUALIFICATION.json |
| de166472…96c4 | 8480986 | outputs/audit/M7D1_GPAT_DEFERRED_FIX_BACKLOG.md |
| fb9aeb36…92d | b0c59e1 | manifests/split_v1.parquet |
| 65bb83e6…0662 | 493d6ed | manifests/m2_sample_accounting.parquet |
| f3a882c9…173 | 112506b | manifests/inventory.parquet |

The full 64-hex digests of every file above are in `configs/authority_sha256.txt`. The protected production, config and manifest paths are also re-hashed before and after the run in `audit/PROTECTED_FILES_BEFORE_AFTER.json`.

## 3. Frozen decisions relevant to Phase 3

**Wavelet (A10 D11, spec 9.1, M7B R-01).**
- ptwt `haar`, level 1, `reflect`, per RGB channel, fp32 outside autocast.
- Band mapping: cA→LL, cH→LH, cV→HL, cD→HH.
- D11 reconstruction tolerance: max-abs < 1e-5 on uniform[-1,1], [100,3,256,256], CPU seed 42.

**Composition (`composition.py`, A10 D10.4/5, D12).**
- `delta_LL = tanh·0.05`.
- `delta_HF = tanh·scale_hf`.
- `M = sigmoid`, shared over RGB.
- `LL_syn = LL_t + gamma·delta_LL`.
- `XX_syn = XX_t + M·delta_XX`.
- `x_hat = IDWT`, never clamped during training.
- gamma ∈ {0.0 (main), 0.02, 0.05, 0.10 (ablations)}.
- `scale_hf` ∈ [0, 0.15].

**HF curriculum (`schedule.py`).**
- s_hf 0.02→0.05 over u1–5525.
- 0.10 over u5526–16575.
- 0.15 over u16576–66300.

**High-pass (A10 D10.17, M7C2a N-01).** `x − GaussianBlur9×9(σ 1.5)`, reflect-101 torch padding, input in [−1, 1], fp32.

**Spectral (A10 D10.1/2).**
- `S_radial`: log1p power, 128 integer radius bins.
- `S_orient`: 8 bins, DC excluded.

**Decode (`runner_data.py`).** `x = u8/127.5 − 1`. No augmentation.

**Export boundary (A10 D10.20 #20).** Clamp at the output export conversion only.

**Legal uint8 operator.** `teacher_uint8 = clip(round_half_even(255·(x+1)/2), 0, 255)` (M7C2a R-04).
- No GPAT bank exporter exists; GPAT bank generation was never authorised.
- Phase 3 therefore uses `teacher_uint8` as the production-compatible conversion.

**Preprocessing (`preprocess_v1`).**
- Canonical 256×256 RGB uint8.
- CASIA PRECROPPED_112 → INTER_CUBIC.
- MSU and SiW-Mv2 use SCRFD + 1.25 square crop.

**Split (`split_v1`).**
- 70/15/15, group-disjoint within each dataset.
- CASIA and MSU: subject-disjoint.
- SiW-Mv2: canonical-video/content-group disjoint (DEV-012). **Never subject-disjoint wording.**

**Attack map (`attack_map_v1` rev 2).**
- CASIA: 3/4/HR_2, 5/6/HR_3 → print; 7/8/HR_4 → replay.
- MSU: printed_photo → print; ipad/iphone_video → replay.
- SiW-Mv2: 14 raw types → print, replay, mask_2d, mask_3d, partial, makeup.

## 4. Existing completed diagnostics (not repeated)

- **M7C2a CPU qualification.** D11 max-abs < 1e-5; gamma0 LL exact.
- **M7C2b static core.**
- **M7C3 GPU qualification.**
  - `gamma0_LL_exact: true`.
  - Zero residual: `x_hat = IDWT(DWT(x_t))` with max-abs 0.0.
  - Teacher parity.
- **GPAT training history (M7D1 backlog).**
  - Seed 42 A1: 60 epochs, best EMA epoch 28.
  - Seed 1337: stage-1 collapse (u2167 onset, owner-stopped at u15107).
  - GPAT is owner-deferred.

Phase 3 does not re-run these. It verifies the *mathematical* properties independently on synthetic tensors (P3.01).

## 5. Unresolved decisions (unchanged by Phase 3)

- The M12 design-freeze DRAFT and the future evaluation-authority DRAFT (OPEN-1…6) await the owner.
- The RC1 seed-1337 replay is not authorised.
- The confirmatory population and the spec-matrix scope are undecided.
- DINOv3 is undecided.

## 6. Scope of the Phase 3 authorisation

**Authorised (this task):**
- read-only inspection;
- SSH to the existing host;
- TRAIN-only, read-only data access;
- isolated research code, configs and outputs;
- CPU numerical experiments;
- lightweight TRAIN-only group-CV probes;
- limited GPU use for one CUDA autocast-boundary check while the GPU was idle;
- reports;
- synchronisation of outputs.

**Not authorised and not done:**
- production code or config change;
- split change or relabelling;
- bank regeneration;
- detector retraining;
- TEST inference or any TEST/VAL access;
- GPAT training, bank or downstream work;
- DINOv3;
- the seed-1337 RC1 replay;
- checkpoint resume or overwrite;
- draft activation;
- Phase 3C (geometry, identity) and 3D.

## 7. Contradictions and gaps between sources

1. **`split_v1.sha256` is not the face hash.** It is the frame hash: `original_frame_bytes` for CASIA, `m2_canonical_frame_png` for MSU and SiW-Mv2. It equals `m2_sample_accounting.frame_png_sha256` in 100% of TRAIN rows, not `face_png_sha256`. The firewall uses the frame hash for cross-manifest identity and `face_png_sha256` for file integrity. The first smoke attempt failed on the wrong assumption; that failure is preserved in `launch/smoke_r1.attempt1_allowlist_check.log`.
2. **PyWavelets version mismatch.** M7C2A recorded PyWavelets 1.9.0 for the laptop CPU venv, but that venv now imports pywt 1.8.0. The host `gpat-m7-gpu` env also has 1.8.0. The Haar filters are identical across versions, so this has no effect on the results; it is recorded only as a version discrepancy.
3. **No GPAT export function exists.** The export audit uses the qualified `teacher_uint8` rule. This is an assumption about the future export path, not a frozen fact.
4. **Phase 1 and Phase 2 documents are missing.** The hypotheses come from the owner's Phase 3 brief and are re-derived here.
5. **Host clone is older than HEAD.** The host clone is at `18ba00e`. Every GPAT and frozen file used is byte-identical to HEAD and to `1af2c32`.

## 8. Scientific limitations known in advance

- **Post-TEST status.** The previous-work TEST population was evaluated in M11. Phase 3 is therefore post-exposure exploratory work, restricted to TRAIN and blind to TEST and VAL.
- **No subject identity for SiW-Mv2.** Its content groups are not subjects, so identity can leak across CV folds inside SiW-Mv2.
- **Observational statistics.** They can show association only, not pure spoof residuals.
- **No real paired spoof ground truth.** Same-subject spoof/live pairs are not pixel-aligned, so a real "spoof residual" cannot be defined.
