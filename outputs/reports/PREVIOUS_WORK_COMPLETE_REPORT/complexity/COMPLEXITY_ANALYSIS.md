# Previous-work hardware-independent complexity analysis

Status: **PROFILED** under convention GPAT-CPX-1 ([protocol](complexity_protocol.yaml)). Independent validation: [audit/COMPLEXITY_INDEPENDENT_AUDIT.md](audit/COMPLEXITY_INDEPENDENT_AUDIT.md). The report chapter is Chapter 21 of the [HTML](../Previous_Work_Complete_Report.html) and [DOCX](../Previous_Work_Complete_Report.docx) compendium (tables T35-T41, figures F32-F36).

Scope: parameters, MACs, FLOPs and standardised weight size only. No training, no scientific image generation, no face image, bank, VAL or TEST access, no inference on data, no latency, throughput, utilisation, memory or energy measurement. Synthetic tensors at batch size 1; checkpoints opened read-only for identity.

| Method | Component | Params (M) | Trainable (M) | MACs (G) | FLOPs (G) | FP32 (MB) | FP16 (MB) | Coverage |
|---|---|---:|---:|---:|---:|---:|---:|---|
| E00 | No generator (real TRAIN only) | N/A | N/A | N/A | N/A | N/A | N/A | NOT_APPLICABLE_NO_GENERATOR |
| E01 | Non-learned augmentation pipeline (8 operators) | 0.000 | 0.000 | N/A | N/A | 0.000 | 0.000 | NOT_APPLICABLE_NON_NEURAL |
| E02 | Non-learned FFT amplitude substitution | 0.000 | 0.000 | N/A | N/A | 0.000 | 0.000 | NOT_APPLICABLE_NON_NEURAL |
| E03 | Generator network (Gen ops for s, b, C, T) | 0.812 | 0.812 | 11.723 | 23.734 | 3.248 | 1.624 | FULL_FORWARD |
| E03 | Generation forward (Gen + trace warp + synthesis) | 0.812 | 0.812 | 11.723 | 23.740 | 3.248 | 1.624 | FULL_FORWARD |
| E04 | Generator network (frequency input, encoder-decoder, P, low-pass B/C) | 1.015 | 1.015 | 9.192 | 18.506 | 4.059 | 2.029 | FULL_FORWARD |
| E04 | Generation forward (generator + 5 warps + physical synthesis) | 1.015 | 1.015 | 9.192 | 18.520 | 4.059 | 2.029 | FULL_FORWARD |
| E05 | Encoder E (one forward) | 0.930 | 0.930 | 1.637 | 3.299 | 3.720 | 1.860 | FULL_FORWARD |
| E05 | Generator G (one forward) | 3.699 | 3.699 | 32.810 | 65.871 | 14.797 | 7.398 | FULL_FORWARD |
| E05 | Generation forward (2 x E + G) | 4.629 | 4.629 | 36.084 | 72.469 | 18.517 | 9.258 | FULL_FORWARD |
| E06c | Generation forward (Decoder_s, whole network) | 19.887 | 19.887 | 9.264 | 18.575 | 79.550 | 39.775 | FULL_FORWARD |
| E06b | Generation forward (Decoder_s, whole network) | 19.887 | 19.887 | 9.264 | 18.575 | 79.550 | 39.775 | FULL_FORWARD |
| Detector | ResNet-18 detector (one 224 x 224 frame) | 11.177 | 11.177 | 1.814 | 3.642 | 44.708 | 22.354 | FULL_FORWARD |

N/A is never zero compute. NOT_APPLICABLE_NO_GENERATOR: E00 trains the detector on real TRAIN data only; generator parameters, MACs, FLOPs and size do not exist. NOT_APPLICABLE_NON_NEURAL: no learned parameters; the eight operators run in heterogeneous CPU libraries (LittleCMS colour transforms, OpenCV filters, PIL resampling, numpy) for which no audited arithmetic-count convention exists. Compute is not zero. NOT_APPLICABLE_NON_NEURAL: no learned parameters. The arithmetic of numpy pocketfft depends on its mixed-radix factorisation and is not established implementation-faithfully, so no total is given; the transforms are O(N log N) per 256 x 256 channel. Compute is not zero.

## Training-only modules (never part of generation cost)

| Method | Component | Params | Trainable | MACs | FLOPs | Coverage |
|---|---|---:|---:|---:|---:|---|
| E03 | Discriminator Disc/d1 (256 x 256) | 161,282 | 161,282 | 247,726,080 | 506,268,224 | FULL_FORWARD |
| E03 | Discriminator Disc/d2 (160 x 160) | 161,282 | 161,282 | 96,768,000 | 197,761,376 | FULL_FORWARD |
| E03 | Discriminator Disc/d3 (40 x 40) | 161,282 | 161,282 | 6,048,000 | 12,360,626 | FULL_FORWARD |
| E04 | Discriminator D1 (resize to 32) | 187,297 | 187,297 | 4,073,472 | 8,264,352 | FULL_FORWARD |
| E04 | Discriminator D2 (resize to 96) | 187,297 | 187,297 | 36,661,248 | 74,374,048 | FULL_FORWARD |
| E04 | Discriminator D3 (256) | 187,297 | 187,297 | 260,702,208 | 528,878,208 | FULL_FORWARD |
| E04 | Discriminator D4 (256, synthesis branch) | 187,297 | 187,297 | 260,702,208 | 528,878,208 | FULL_FORWARD |
| E05 | Image discriminator (ImageD) | 28,859,521 | 28,859,521 | 47,023,469,056 | 94,182,027,138 | FULL_FORWARD |
| E05 | Patch co-occurrence discriminator (PatchD) | 24,522,145 | 24,522,145 | N/A | N/A | NOT_PROFILED_TRAINING_ONLY |
| E06c | Attack classifier (netCls) | 129 | 0 | 128 | 257 | FULL_FORWARD |
| E06c | Encoder (netE_vis, live) | 11,692,640 | 11,692,640 | 1,056,440,320 | 2,125,074,304 | FULL_FORWARD |
| E06c | Encoder_s (netE_nir, spoof) | 13,790,048 | 13,790,048 | 1,058,537,472 | 2,129,268,864 | FULL_FORWARD |
| E06c | LightCNN-29v2 identity network (netIP, frozen) | 10,475,872 | 0 | 3,617,062,912 | 7,247,102,208 | FULL_FORWARD |
| E06b | Attack classifier (netCls) | 258 | 0 | 256 | 514 | FULL_FORWARD |
| E06b | Encoder (netE_vis, live) | 11,692,640 | 11,692,640 | 1,056,440,320 | 2,125,074,304 | FULL_FORWARD |
| E06b | Encoder_s (netE_nir, spoof) | 13,790,048 | 13,790,048 | 1,058,537,472 | 2,129,268,864 | FULL_FORWARD |
| E06b | LightCNN-29v2 identity network (netIP, frozen) | 10,475,872 | 0 | 3,617,062,912 | 7,247,102,208 | FULL_FORWARD |

## Identity

- Detector: 24 selected M10 checkpoints; file and state SHA256 match M10: True; strict load into the profiled ResNet-18: True; one architecture (11177025 parameter elements).
- Generators: three seeds each for E03, E04, E05, E06b and E06c verified against the closure registries ([model registry](complexity_model_registry.json)).
- E06b and E06c share the generation architecture: True.

## Files

- `complexity_results.json` / `.csv`: the registry (exact integers plus display units).
- `complexity_operator_coverage.csv`: every executed operator type per component.
- `complexity_model_registry.json`, `complexity_source_provenance.json`: identities and provenance.
- `logs/raw/*.json`: raw profiler records; `logs/host/`: exact host commands and logs.
- `scripts/`: profiler, host runner, collector and independent validator.

## Rebuild

Profiling (GPU host, frozen environments): `scripts/run_profiling_host.sh <work_dir>`. Then, from the repository root:

    python outputs/reports/PREVIOUS_WORK_COMPLETE_REPORT/complexity/scripts/collect_complexity_results.py
    python outputs/reports/PREVIOUS_WORK_COMPLETE_REPORT/complexity/scripts/validate_complexity_results.py
