# M10 ResNet-18 TRAIN/VAL matrix closure

Status: **M10_ALL_24_TRAIN_VAL_RUNS_COMPLETED_AND_AUDITED** (24/24 runs completed and audited)

VAL findings only. TEST was not accessed. These are not benchmark (TEST) results.

| Seed | E00 | E01 | E02 | E03 | E04 | E05 | E06b | E06c |
|---|---|---|---|---|---|---|---|---|
| 42 | PASS ep26 ACER 0.0000 | PASS ep14 ACER 0.0087 | PASS ep25 ACER 0.0033 | PASS ep21 ACER 0.0054 | PASS ep16 ACER 0.0066 | PASS ep19 ACER 0.0033 | PASS ep27 ACER 0.0033 | PASS ep10 ACER 0.0033 |
| 1337 | PASS ep18 ACER 0.0021 | PASS ep14 ACER 0.0108 | PASS ep27 ACER 0.0033 | PASS ep8 ACER 0.0000 | PASS ep18 ACER 0.0126 | PASS ep9 ACER 0.0033 | PASS ep7 ACER 0.0033 | PASS ep17 ACER 0.0000 |
| 2026 | PASS ep23 ACER 0.0000 | PASS ep8 ACER 0.0126 | PASS ep30 ACER 0.0042 | PASS ep22 ACER 0.0000 | PASS ep10 ACER 0.0084 | PASS ep16 ACER 0.0021 | PASS ep22 ACER 0.0021 | PASS ep20 ACER 0.0000 |

## VAL summary by group (selected checkpoints; mean ± sample SD over seeds)

| Group | Track | Seeds | VAL video ACER | VAL video AUC |
|---|---|---|---|---|
| E00 | binary | 3 | 0.0007 ± 0.0012 | 1.0000 ± 0.0000 |
| E01 | A_FAIR_COMMON_IDENTITY_FREE | 3 | 0.0107 ± 0.0019 | 0.9989 ± 0.0004 |
| E02 | A_FAIR_COMMON_IDENTITY_FREE | 3 | 0.0036 ± 0.0005 | 0.9997 ± 0.0000 |
| E03 | A_FAIR_COMMON_IDENTITY_FREE | 3 | 0.0018 ± 0.0031 | 0.9999 ± 0.0001 |
| E04 | A_FAIR_COMMON_IDENTITY_FREE | 3 | 0.0092 ± 0.0031 | 0.9988 ± 0.0007 |
| E05 | A_FAIR_COMMON_IDENTITY_FREE | 3 | 0.0029 ± 0.0007 | 0.9998 ± 0.0002 |
| E06b | B_NATIVE_FULL_SECONDARY | 3 | 0.0029 ± 0.0007 | 0.9998 ± 0.0002 |
| E06c | A_FAIR_COMMON_IDENTITY_FREE | 3 | 0.0011 ± 0.0019 | 1.0000 ± 0.0001 |

## Runs

| Group | Seed | Run ID | Audit | Epoch | Threshold | Checkpoint SHA256 |
|---|---|---|---|---|---|---|
| E00 | 42 | ebda05b0710f8fc6 | 30/30 | 26 | 0.391842 | `80c4b4d89fa96df017102c6672ef7a54edab2963cbeda8ba9dc4c59ef63fb7ce` |
| E01 | 42 | f7ffe7dd3b3aa1f1 | 30/30 | 14 | 0.496339 | `d2f31c851e1ac01690cb402089d73f2a99bd26644eb5b30b52d361c0814a1c1a` |
| E02 | 42 | d421a0f6cb864501 | 30/30 | 25 | 0.376467 | `d34fe395e152591110a814cc29506a3190840279008e6fe45e380d214d36a65d` |
| E03 | 42 | f8e899026bb9176e | 30/30 | 21 | 0.860896 | `d9e85196b9fc0e24dda6055f6a3c0a077b3c8215f40d269a656c98c225bd779e` |
| E04 | 42 | 9d3552e5ee4a7f50 | 30/30 | 16 | 0.663881 | `ddc0879a17ebf7b092d2c1b12673a9220b21c1601f6294676371d16ea4e491d4` |
| E05 | 42 | 367572e44fe48bcd | 30/30 | 19 | 0.302853 | `854ac18327654421a05ffa72f30a200279df3d90b6babcaeed7d9abc6c935943` |
| E06b | 42 | 5025c61b6d0bd27e | 30/30 | 27 | 0.6991 | `7fc0a5030903aea20964cbcdedabf30701c3c47c82f4b94e06348de22eb1f4e3` |
| E06c | 42 | 4d236102e57bceb7 | 30/30 | 10 | 0.556052 | `8e07c736e8aa01d7fbfa112068924f0a8b8d272f3350fa638f4112ede4784efc` |
| E00 | 1337 | f0bd3d74af7287ee | 30/30 | 18 | 0.829014 | `014b6354d19a4433c9303e308a3ae883c5d6f1851283a2bcc9f4fa966ad5c240` |
| E01 | 1337 | ff274198213ba09f | 30/30 | 14 | 0.665629 | `7e0b712fc4025dd7fc40888153072bcf67c031a0ca26863103765060c80e9121` |
| E02 | 1337 | 7c298e53cc8a69a9 | 30/30 | 27 | 0.595398 | `fb64e4f2b4f72a753d35ee8ac8a59733f6d391185877b9329f27ae74983ea0d6` |
| E03 | 1337 | 3d066302258edb1e | 30/30 | 8 | 0.682799 | `31332047ad008a0429bfd45de95e4990da424d5d9869cb9a4587274cde3edf0e` |
| E04 | 1337 | 030ac4ea51cc74cc | 30/30 | 18 | 0.975525 | `1ee6ada46ea6e45eca5acbe2e8ab3b21b00e8964ff019e2227346f19ba6fddf5` |
| E05 | 1337 | 10126d71912b255a | 30/30 | 9 | 0.983678 | `124fa5c3f1f76125d3f186495045f90540c0a3577810e59b6e1839c88df69d20` |
| E06b | 1337 | 2fa27574c35cfd19 | 30/30 | 7 | 0.633109 | `923c498404ae06c2368ca2247a612fa1fe1efe00ef0c7c1a7fedbe64e07e5050` |
| E06c | 1337 | 8db766213a2983af | 30/30 | 17 | 0.551256 | `597e2d0ed0e6d288341bb01f84ba75f9e49f6eacb4a085bd87bb2ebfb008b8cd` |
| E00 | 2026 | 8cadcebd8a361989 | 30/30 | 23 | 0.862301 | `af72df62e1ece416329c40de27b15f6bbee43d64c23f0b43d2a74c31acf907e1` |
| E01 | 2026 | 69b2a49d2d86a351 | 30/30 | 8 | 0.640269 | `47fe1051427212c3268a813d84fd4c0051073dec36ed1d6d9c1aec18060b6440` |
| E02 | 2026 | 0a932840a2e7680e | 30/30 | 30 | 0.908155 | `ad82c9a74aa4f268619b703162bccf510df634a453e927f3976cddcda315fe34` |
| E03 | 2026 | 8600d8089434ce96 | 30/30 | 22 | 0.375601 | `687c2cbbc68f2346626d50590cb2ec864fad99acf170b87bfb83092b36a25865` |
| E04 | 2026 | 6d6752d9acd5ac6b | 30/30 | 10 | 0.698679 | `3d7c379a69c11d2266137aa31c2ea3eb56043d4efe580960968a0ebb30df6f31` |
| E05 | 2026 | c63c29dd909f98dc | 30/30 | 16 | 0.769369 | `84f9199f7dc96575a0c7927f656dd52c181caa315603049024f12ae1ef97c75c` |
| E06b | 2026 | 8a58f6af73b292ef | 30/30 | 22 | 0.747231 | `a6366025e978d1d089adb38376ebe52a7dfe1721cab88f31066f2d180c969b82` |
| E06c | 2026 | 028ebe2de409a71c | 30/30 | 20 | 0.383162 | `77075c824aa962466f55fb09299e09ccbd9e16f7972d172ec6a97d3e82c756d4` |

## Disclosures

- E05 PCGAN: controlled architecture resolution; low-contrast outputs; seed 1337 bank near-collapse disclosed and retained under RAW-MATCHED (O6), no quality filter (outputs/audit/LEARNED_BANK_PRODUCTION_E05_FAMILY_CLOSURE.json)
- E04 Physics-STD: CONTROLLED_ADAPTATION, not an official Physics-STD inference reproduction; clipped outputs included under RAW-MATCHED (outputs/audit/LEARNED_BANK_PRODUCTION_E04_FAMILY_CLOSURE.json)
- E06b DSDG-NATIVE: track B_NATIVE_FULL_SECONDARY (O7); reported separately, never pooled into the common identity-free primary comparison (A_FAIR_COMMON_IDENTITY_FREE)
- E00: real-only binary baseline (no synthetic image)

Checkpoint bytes: single copy on the HDD detector root (no independent backup).
