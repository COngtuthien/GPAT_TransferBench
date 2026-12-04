# Complexity independent audit

**PASS** — 271/271 checks; 409 logged contraction invocations recomputed from their shapes.

The validator imports no deep-learning framework and constructs no model. It recomputes the registry by routes independent of the profiler: closed-form layer derivations (ResNet-18: 1,813,561,856 MACs, 11,177,025 parameters; DSDG Decoder_s: 9,264,168,960 MACs, 19,887,494 parameters), per-invocation recomputation, the parameter constants frozen in the training code, checkpoint state and checkpoint-index element counts, weight-size arithmetic, batch scaling, fixture and FIR-rule evidence, source identity and data-access counters.

| Check | Result | Detail |
|---|---|---|
| protocol convention id equals profiler | PASS |  |
| protocol: 1 MAC = 2 FLOPs | PASS |  |
| protocol bilinear rule equals profiler (7) | PASS |  |
| protocol element-wise coefficient equals profiler tables | PASS |  |
| protocol hash recorded in results | PASS |  |
| normalisation rule: inference 4n + 2C | PASS |  |
| normalisation rule: statistics 8n + 4G (affine) | PASS |  |
| every raw record produced by the committed profiler | PASS |  |
| raw record hashes equal the registry | PASS |  |
| raw record hashes equal the host listing | PASS |  |
| no data access in any profiling process | PASS |  |
| training guards installed in every PyTorch process | PASS |  |
| CPU profiling except E05 | PASS |  |
| ResNet-18 MACs equal the closed form | PASS | 1813561856 vs 1813561856 |
| ResNet-18 parameters equal the closed form | PASS | 11177025 |
| ResNet-18 parameters equal torchvision 11,689,512 - 513,000 + 513 | PASS |  |
| ResNet-18 contraction FLOPs = 2 x MACs | PASS |  |
| E06b Decoder_s MACs equal the closed form | PASS | 9264168960 vs 9264168960 |
| E06b Decoder_s parameters equal the closed form | PASS | 19887494 |
| E06c Decoder_s MACs equal the closed form | PASS | 9264168960 vs 9264168960 |
| E06c Decoder_s parameters equal the closed form | PASS | 19887494 |
| DSDG parameters equal the frozen NETG_PARAMETERS constant | PASS |  |
| E05 Encoder parameters equal the frozen training COUNTS | PASS | 929960 vs 929960 |
| E05 Generator parameters equal the frozen training COUNTS | PASS | 3699233 vs 3699233 |
| E05 ImageD parameters equal the frozen training COUNTS | PASS | 28859521 vs 28859521 |
| E05 PatchD parameters equal the frozen training COUNTS | PASS | 24522145 vs 24522145 |
| DSDG optimizer parameter set is netE_nir, netE_vis, netG (bec9331) | PASS | {'netE_vis', 'netE_nir', 'netG'} |
| E06b trainable parameters follow the optimizer set (netCls and netIP 0) | PASS |  |
| E06c trainable parameters follow the optimizer set (netCls and netIP 0) | PASS |  |
| E05 optimizer groups cover all four modules (all parameters trainable) | PASS |  |
| detector.json:resnet18_detector MACs recomputed from logged shapes | PASS | 1813561856 vs 1813561856 |
| detector.json:resnet18_detector FLOPs = 2 MACs + bias + other | PASS |  |
| detector.json:resnet18_detector no unsupported operator | PASS |  |
| dsdg_E06b.json:dsdg_decoder_generation_forward MACs recomputed from logged shapes | PASS | 9264168960 vs 9264168960 |
| dsdg_E06b.json:dsdg_decoder_generation_forward FLOPs = 2 MACs + bias + other | PASS |  |
| dsdg_E06b.json:dsdg_decoder_generation_forward no unsupported operator | PASS |  |
| dsdg_E06b.json:dsdg_encoder_spoof MACs recomputed from logged shapes | PASS | 1058537472 vs 1058537472 |
| dsdg_E06b.json:dsdg_encoder_spoof FLOPs = 2 MACs + bias + other | PASS |  |
| dsdg_E06b.json:dsdg_encoder_spoof no unsupported operator | PASS |  |
| dsdg_E06b.json:dsdg_encoder_live MACs recomputed from logged shapes | PASS | 1056440320 vs 1056440320 |
| dsdg_E06b.json:dsdg_encoder_live FLOPs = 2 MACs + bias + other | PASS |  |
| dsdg_E06b.json:dsdg_encoder_live no unsupported operator | PASS |  |
| dsdg_E06b.json:dsdg_attack_classifier MACs recomputed from logged shapes | PASS | 256 vs 256 |
| dsdg_E06b.json:dsdg_attack_classifier FLOPs = 2 MACs + bias + other | PASS |  |
| dsdg_E06b.json:dsdg_attack_classifier no unsupported operator | PASS |  |
| dsdg_E06b.json:dsdg_identity_network MACs recomputed from logged shapes | PASS | 3617062912 vs 3617062912 |
| dsdg_E06b.json:dsdg_identity_network FLOPs = 2 MACs + bias + other | PASS |  |
| dsdg_E06b.json:dsdg_identity_network no unsupported operator | PASS |  |
| dsdg_E06c.json:dsdg_decoder_generation_forward MACs recomputed from logged shapes | PASS | 9264168960 vs 9264168960 |
| dsdg_E06c.json:dsdg_decoder_generation_forward FLOPs = 2 MACs + bias + other | PASS |  |
| dsdg_E06c.json:dsdg_decoder_generation_forward no unsupported operator | PASS |  |
| dsdg_E06c.json:dsdg_encoder_spoof MACs recomputed from logged shapes | PASS | 1058537472 vs 1058537472 |
| dsdg_E06c.json:dsdg_encoder_spoof FLOPs = 2 MACs + bias + other | PASS |  |
| dsdg_E06c.json:dsdg_encoder_spoof no unsupported operator | PASS |  |
| dsdg_E06c.json:dsdg_encoder_live MACs recomputed from logged shapes | PASS | 1056440320 vs 1056440320 |
| dsdg_E06c.json:dsdg_encoder_live FLOPs = 2 MACs + bias + other | PASS |  |
| dsdg_E06c.json:dsdg_encoder_live no unsupported operator | PASS |  |
| dsdg_E06c.json:dsdg_attack_classifier MACs recomputed from logged shapes | PASS | 128 vs 128 |
| dsdg_E06c.json:dsdg_attack_classifier FLOPs = 2 MACs + bias + other | PASS |  |
| dsdg_E06c.json:dsdg_attack_classifier no unsupported operator | PASS |  |
| dsdg_E06c.json:dsdg_identity_network MACs recomputed from logged shapes | PASS | 3617062912 vs 3617062912 |
| dsdg_E06c.json:dsdg_identity_network FLOPs = 2 MACs + bias + other | PASS |  |
| dsdg_E06c.json:dsdg_identity_network no unsupported operator | PASS |  |
| e03.json:stdn_generator_network MACs recomputed from logged shapes | PASS | 11722752000 vs 11722752000 |
| e03.json:stdn_generator_network FLOPs = 2 MACs + bias + other | PASS |  |
| e03.json:stdn_generator_network no unsupported operator | PASS |  |
| e03.json:stdn_generation_forward MACs recomputed from logged shapes | PASS | 11722752000 vs 11722752000 |
| e03.json:stdn_generation_forward FLOPs = 2 MACs + bias + other | PASS |  |
| e03.json:stdn_generation_forward no unsupported operator | PASS |  |
| e03.json:stdn_discriminator_d1 MACs recomputed from logged shapes | PASS | 247726080 vs 247726080 |
| e03.json:stdn_discriminator_d1 FLOPs = 2 MACs + bias + other | PASS |  |
| e03.json:stdn_discriminator_d1 no unsupported operator | PASS |  |
| e03.json:stdn_discriminator_d2 MACs recomputed from logged shapes | PASS | 96768000 vs 96768000 |
| e03.json:stdn_discriminator_d2 FLOPs = 2 MACs + bias + other | PASS |  |
| e03.json:stdn_discriminator_d2 no unsupported operator | PASS |  |
| e03.json:stdn_discriminator_d3 MACs recomputed from logged shapes | PASS | 6048000 vs 6048000 |
| e03.json:stdn_discriminator_d3 FLOPs = 2 MACs + bias + other | PASS |  |
| e03.json:stdn_discriminator_d3 no unsupported operator | PASS |  |
| e04.json:physstd_generator_network MACs recomputed from logged shapes | PASS | 9191817216 vs 9191817216 |
| e04.json:physstd_generator_network FLOPs = 2 MACs + bias + other | PASS |  |
| e04.json:physstd_generator_network no unsupported operator | PASS |  |
| e04.json:physstd_generation_forward MACs recomputed from logged shapes | PASS | 9191817216 vs 9191817216 |
| e04.json:physstd_generation_forward FLOPs = 2 MACs + bias + other | PASS |  |
| e04.json:physstd_generation_forward no unsupported operator | PASS |  |
| e04.json:physstd_discriminator_D1 MACs recomputed from logged shapes | PASS | 4073472 vs 4073472 |
| e04.json:physstd_discriminator_D1 FLOPs = 2 MACs + bias + other | PASS |  |
| e04.json:physstd_discriminator_D1 no unsupported operator | PASS |  |
| e04.json:physstd_discriminator_D2 MACs recomputed from logged shapes | PASS | 36661248 vs 36661248 |
| e04.json:physstd_discriminator_D2 FLOPs = 2 MACs + bias + other | PASS |  |
| e04.json:physstd_discriminator_D2 no unsupported operator | PASS |  |
| e04.json:physstd_discriminator_D3 MACs recomputed from logged shapes | PASS | 260702208 vs 260702208 |
| e04.json:physstd_discriminator_D3 FLOPs = 2 MACs + bias + other | PASS |  |
| e04.json:physstd_discriminator_D3 no unsupported operator | PASS |  |
| e04.json:physstd_discriminator_D4 MACs recomputed from logged shapes | PASS | 260702208 vs 260702208 |
| e04.json:physstd_discriminator_D4 FLOPs = 2 MACs + bias + other | PASS |  |
| e04.json:physstd_discriminator_D4 no unsupported operator | PASS |  |
| e05.json:pcgan_encoder MACs recomputed from logged shapes | PASS | 1637180096 vs 1637180096 |
| e05.json:pcgan_encoder FLOPs = 2 MACs + bias + other | PASS |  |
| e05.json:pcgan_encoder no unsupported operator | PASS |  |
| e05.json:pcgan_generator MACs recomputed from logged shapes | PASS | 32809992192 vs 32809992192 |
| e05.json:pcgan_generator FLOPs = 2 MACs + bias + other | PASS |  |
| e05.json:pcgan_generator no unsupported operator | PASS |  |
| e05.json:pcgan_generation_forward MACs recomputed from logged shapes | PASS | 36084352384 vs 36084352384 |
| e05.json:pcgan_generation_forward FLOPs = 2 MACs + bias + other | PASS |  |
| e05.json:pcgan_generation_forward no unsupported operator | PASS |  |
| e05.json:pcgan_image_discriminator MACs recomputed from logged shapes | PASS | 47023469056 vs 47023469056 |
| e05.json:pcgan_image_discriminator FLOPs = 2 MACs + bias + other | PASS |  |
| e05.json:pcgan_image_discriminator no unsupported operator | PASS |  |
| E05 generation MACs = 2 x encoder + generator | PASS |  |
| E05 generation FLOPs = 2 x encoder + generator | PASS |  |
| E05 generation parameters = encoder + generator | PASS |  |
| E05 generation buffers and bytes = encoder + generator (encoder counted once) | PASS |  |
| E03 network MACs = generation-forward MACs (synthesis has no contraction) | PASS |  |
| E03 generation forward = network stage + synthesis stage | PASS |  |
| E04 network MACs = generation-forward MACs (synthesis has no contraction) | PASS |  |
| E04 generation forward = network stage + synthesis stage | PASS |  |
| detector.json:resnet18_detector named_parameters = state_dict parameter entries | PASS |  |
| dsdg_E06b.json:dsdg_decoder_generation_forward named_parameters = state_dict parameter entries | PASS |  |
| dsdg_E06b.json:dsdg_encoder_spoof named_parameters = state_dict parameter entries | PASS |  |
| dsdg_E06b.json:dsdg_encoder_live named_parameters = state_dict parameter entries | PASS |  |
| dsdg_E06b.json:dsdg_attack_classifier named_parameters = state_dict parameter entries | PASS |  |
| dsdg_E06b.json:dsdg_identity_network named_parameters = state_dict parameter entries | PASS |  |
| dsdg_E06c.json:dsdg_decoder_generation_forward named_parameters = state_dict parameter entries | PASS |  |
| dsdg_E06c.json:dsdg_encoder_spoof named_parameters = state_dict parameter entries | PASS |  |
| dsdg_E06c.json:dsdg_encoder_live named_parameters = state_dict parameter entries | PASS |  |
| dsdg_E06c.json:dsdg_attack_classifier named_parameters = state_dict parameter entries | PASS |  |
| dsdg_E06c.json:dsdg_identity_network named_parameters = state_dict parameter entries | PASS |  |
| e05.json:pcgan_encoder named_parameters = state_dict parameter entries | PASS |  |
| e05.json:pcgan_generator named_parameters = state_dict parameter entries | PASS |  |
| e05.json:pcgan_image_discriminator named_parameters = state_dict parameter entries | PASS |  |
| e05.json:pcgan_patch_discriminator named_parameters = state_dict parameter entries | PASS |  |
| E05 seed 42 Encoder: checkpoint = params + persistent buffers + same keys | PASS |  |
| E05 seed 42 Generator: checkpoint = params + persistent buffers + same keys | PASS |  |
| E05 seed 42 ImageD: checkpoint = params + persistent buffers + same keys | PASS |  |
| E05 seed 42 PatchD: checkpoint = params + persistent buffers + same keys | PASS |  |
| E05 seed 1337 Encoder: checkpoint = params + persistent buffers + same keys | PASS |  |
| E05 seed 1337 Generator: checkpoint = params + persistent buffers + same keys | PASS |  |
| E05 seed 1337 ImageD: checkpoint = params + persistent buffers + same keys | PASS |  |
| E05 seed 1337 PatchD: checkpoint = params + persistent buffers + same keys | PASS |  |
| E05 seed 2026 Encoder: checkpoint = params + persistent buffers + same keys | PASS |  |
| E05 seed 2026 Generator: checkpoint = params + persistent buffers + same keys | PASS |  |
| E05 seed 2026 ImageD: checkpoint = params + persistent buffers + same keys | PASS |  |
| E05 seed 2026 PatchD: checkpoint = params + persistent buffers + same keys | PASS |  |
| E05 strict load of all four modules | PASS |  |
| E06b seed 42 checkpoint strict load and element count | PASS |  |
| E06b seed 1337 checkpoint strict load and element count | PASS |  |
| E06b seed 2026 checkpoint strict load and element count | PASS |  |
| E06c seed 42 checkpoint strict load and element count | PASS |  |
| E06c seed 1337 checkpoint strict load and element count | PASS |  |
| E06c seed 2026 checkpoint strict load and element count | PASS |  |
| E03 seed 42 checkpoint covers every graph variable | PASS |  |
| E03 seed 42 index generator parameters = profiled parameters | PASS |  |
| E03 seed 42 index discriminator parameters = profiled discriminators | PASS |  |
| E03 seed 1337 checkpoint covers every graph variable | PASS |  |
| E03 seed 1337 index generator parameters = profiled parameters | PASS |  |
| E03 seed 1337 index discriminator parameters = profiled discriminators | PASS |  |
| E03 seed 2026 checkpoint covers every graph variable | PASS |  |
| E03 seed 2026 index generator parameters = profiled parameters | PASS |  |
| E03 seed 2026 index discriminator parameters = profiled discriminators | PASS |  |
| E04 seed 42 checkpoint covers every graph variable | PASS |  |
| E04 seed 42 index generator parameters = profiled parameters | PASS |  |
| E04 seed 42 index discriminator parameters = profiled discriminators | PASS |  |
| E04 seed 1337 checkpoint covers every graph variable | PASS |  |
| E04 seed 1337 index generator parameters = profiled parameters | PASS |  |
| E04 seed 1337 index discriminator parameters = profiled discriminators | PASS |  |
| E04 seed 2026 checkpoint covers every graph variable | PASS |  |
| E04 seed 2026 index generator parameters = profiled parameters | PASS |  |
| E04 seed 2026 index discriminator parameters = profiled discriminators | PASS |  |
| 24 detector checkpoints: file SHA256, state SHA256, strict load, one architecture | PASS |  |
| detector identity rows are the 24 M10 runs | PASS |  |
| E03: three seeds verified | PASS |  |
| E04: three seeds verified | PASS |  |
| E05: three seeds verified | PASS |  |
| E05 seed 42 checkpoint SHA256 equals the closure registry | PASS |  |
| E05 seed 1337 checkpoint SHA256 equals the closure registry | PASS |  |
| E05 seed 2026 checkpoint SHA256 equals the closure registry | PASS |  |
| E06c: three seeds verified | PASS |  |
| E06c seed 42 checkpoint SHA256 equals the closure registry | PASS |  |
| E06c seed 1337 checkpoint SHA256 equals the closure registry | PASS |  |
| E06c seed 2026 checkpoint SHA256 equals the closure registry | PASS |  |
| E06b: three seeds verified | PASS |  |
| E06b seed 42 checkpoint SHA256 equals the closure registry | PASS |  |
| E06b seed 1337 checkpoint SHA256 equals the closure registry | PASS |  |
| E06b seed 2026 checkpoint SHA256 equals the closure registry | PASS |  |
| E00:no_generator N/A row carries a reason | PASS |  |
| E01:fas_aug_pipeline weight bytes and units | PASS |  |
| E02:freqsub_pipeline weight bytes and units | PASS |  |
| E03:stdn_generator_network weight bytes and units | PASS |  |
| E03:stdn_generation_forward weight bytes and units | PASS |  |
| E04:physstd_generator_network weight bytes and units | PASS |  |
| E04:physstd_generation_forward weight bytes and units | PASS |  |
| E05:pcgan_encoder weight bytes and units | PASS |  |
| E05:pcgan_generator weight bytes and units | PASS |  |
| E05:pcgan_generation_forward weight bytes and units | PASS |  |
| E06c:dsdg_decoder_generation_forward weight bytes and units | PASS |  |
| E06b:dsdg_decoder_generation_forward weight bytes and units | PASS |  |
| SHARED:resnet18_detector weight bytes and units | PASS |  |
| E03:stdn_discriminator_d1 weight bytes and units | PASS |  |
| E03:stdn_discriminator_d2 weight bytes and units | PASS |  |
| E03:stdn_discriminator_d3 weight bytes and units | PASS |  |
| E04:physstd_discriminator_D1 weight bytes and units | PASS |  |
| E04:physstd_discriminator_D2 weight bytes and units | PASS |  |
| E04:physstd_discriminator_D3 weight bytes and units | PASS |  |
| E04:physstd_discriminator_D4 weight bytes and units | PASS |  |
| E05:pcgan_image_discriminator weight bytes and units | PASS |  |
| E05:pcgan_patch_discriminator weight bytes and units | PASS |  |
| E06c:dsdg_attack_classifier weight bytes and units | PASS |  |
| E06c:dsdg_encoder_live weight bytes and units | PASS |  |
| E06c:dsdg_encoder_spoof weight bytes and units | PASS |  |
| E06c:dsdg_identity_network weight bytes and units | PASS |  |
| E06b:dsdg_attack_classifier weight bytes and units | PASS |  |
| E06b:dsdg_encoder_live weight bytes and units | PASS |  |
| E06b:dsdg_encoder_spoof weight bytes and units | PASS |  |
| E06b:dsdg_identity_network weight bytes and units | PASS |  |
| E01 non-neural: 0 parameters, MACs/FLOPs N/A (never 0) | PASS |  |
| E02 non-neural: 0 parameters, MACs/FLOPs N/A (never 0) | PASS |  |
| E00 has no generator values | PASS |  |
| detector.json:resnet18_detector MACs linear and FLOPs affine in batch | PASS |  |
| e05.json:pcgan_encoder MACs linear and FLOPs affine in batch | PASS |  |
| dsdg_E06b.json:dsdg_decoder_generation_forward MACs linear and FLOPs affine in batch | PASS |  |
| dsdg_E06b.json production batch 100 = 100 x batch 1 | PASS |  |
| dsdg_E06c.json:dsdg_decoder_generation_forward MACs linear and FLOPs affine in batch | PASS |  |
| dsdg_E06c.json production batch 100 = 100 x batch 1 | PASS |  |
| PyTorch rule fixtures pass (conv, grouped, depthwise, transposed, linear, norms, pools, interpolation) | PASS |  |
| PyTorch fixtures: FlopCounterMode = 2 x MACs | PASS |  |
| PyTorch fixtures: batch and resolution scaling | PASS |  |
| unsupported operators are detected, not hidden | PASS |  |
| TF rule fixtures pass | PASS |  |
| TF profiler Conv2D/Conv2DBackpropInput/MatMul = 2 x MACs on fixtures | PASS |  |
| FIR rule: custom CUDA upfirdn2d equals native reference numerically | PASS |  |
| FIR rule identities hold on every fixture | PASS |  |
| fused_bias_act rule equals the native formula count | PASS |  |
| every profiled generation, detector and PyTorch auxiliary component agrees with its second path | PASS |  |
| E03:stdn_generator_network TF profiler differences are confined to Mul and reconcile with excluded constant/integer work | PASS |  |
| E03:stdn_generation_forward TF profiler differences are confined to Mul and reconcile with excluded constant/integer work | PASS |  |
| E04:physstd_generator_network TF profiler differences are confined to Mul and reconcile with excluded constant/integer work | PASS |  |
| E04:physstd_generation_forward TF profiler differences are confined to Mul and reconcile with excluded constant/integer work | PASS |  |
| E03 every profiled repository file equals its execution-clone commit blob | PASS |  |
| E03 model-definition files identical in the execution clone and snapshot bec9331 | PASS |  |
| E03 every snapshot difference is identity tooling with a recorded reason | PASS |  |
| E03 configuration identical to snapshot bec9331 | PASS |  |
| E03 pinned upstream files verified on host | PASS |  |
| E04 every profiled repository file equals its execution-clone commit blob | PASS |  |
| E04 model-definition files identical in the execution clone and snapshot bec9331 | PASS |  |
| E04 every snapshot difference is identity tooling with a recorded reason | PASS |  |
| E04 configuration identical to snapshot bec9331 | PASS |  |
| E04 pinned upstream files verified on host | PASS |  |
| E05 every profiled repository file equals its execution-clone commit blob | PASS |  |
| E05 model-definition files identical in the execution clone and snapshot bec9331 | PASS |  |
| E05 every snapshot difference is identity tooling with a recorded reason | PASS |  |
| E05 configuration identical to snapshot bec9331 | PASS |  |
| E05 pinned upstream files verified on host | PASS |  |
| E06c every profiled repository file equals its execution-clone commit blob | PASS |  |
| E06c model-definition files identical in the execution clone and snapshot bec9331 | PASS |  |
| E06c every snapshot difference is identity tooling with a recorded reason | PASS |  |
| E06c configuration identical to snapshot bec9331 | PASS |  |
| E06c pinned upstream files verified on host | PASS |  |
| E06b every profiled repository file equals its execution-clone commit blob | PASS |  |
| E06b model-definition files identical in the execution clone and snapshot bec9331 | PASS |  |
| E06b every snapshot difference is identity tooling with a recorded reason | PASS |  |
| E06b configuration identical to snapshot bec9331 | PASS |  |
| E06b pinned upstream files verified on host | PASS |  |
| SHARED every profiled repository file equals its execution-clone commit blob | PASS |  |
| SHARED model-definition files identical in the execution clone and snapshot bec9331 | PASS |  |
| SHARED every snapshot difference is identity tooling with a recorded reason | PASS |  |
| SHARED configuration identical to snapshot bec9331 | PASS |  |
| SHARED pinned upstream files verified on host | PASS |  |
| E06b and E06c share the generation architecture | PASS |  |
| CSV and JSON registry rows agree | PASS |  |
| M10/M11/M12 evidence, configs and code unchanged since bec9331 | PASS |  |
| M11 closure status unchanged | PASS |  |
