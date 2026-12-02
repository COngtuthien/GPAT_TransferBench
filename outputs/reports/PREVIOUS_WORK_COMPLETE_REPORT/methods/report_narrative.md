# 1. Executive Scientific Summary

GPAT-TransferBench v1.0 evaluated one real-only reference and seven synthetic-augmentation variants under a frozen ResNet-18 protocol. M10 closed 24 TRAIN/VAL runs. M11 evaluated each retained detector in one audited TEST pass and verified the backup of 169 files (16,253,804 bytes). M12 reviewed the outcome and archived an independent audit. This compendium draws on saved aggregate records, training histories and source contracts. It covers 24 detectors, 21 banks and 15 learned-generator runs.

{{headlines}}

The evaluated population consists of 379 videos, with 230 spoof and 149 bona fide, drawn from three datasets. SiW-Mv2 contributes 255 videos. E06b DSDG-NATIVE belongs to the secondary native track. E04 Physics-STD is a **CONTROLLED_ADAPTATION**, denoted E04* in compact tables and plots. PCGAN seed 1337 has a disclosed near-collapse in the retained RAW-MATCHED bank.

# 2. Research Background and Objectives

Presentation attack detection assigns a spoof score to a face presentation. The benchmark examines whether different sources of synthetic augmentation accompany changes in the performance of a common detector. Real data, detector architecture, model selection, threshold rule and TEST population are shared. Video is the primary evaluation unit.

Track A includes E01, E02, E03, E04, E05 and E06c. E00 gives the real-only comparison. E06b uses the native/full secondary track. DiffFAS was excluded under Amendment A9. Sequential milestones M11 and M12 refer here to previous-work TEST and its analysis. The frozen specification also uses these labels for separate research milestones.

{{T02}}
{{F03}}

# 3. Datasets and Experimental Protocol

CASIA-FASD, MSU-MFSD and SiW-Mv2 enter through the dataset and decoder authorities of M1. M3 allocates canonical videos to TRAIN, VAL and TEST under nominal proportions of 70%, 15% and 15%. CASIA-FASD and MSU-MFSD allocation uses globally scoped subject IDs. The SiW-Mv2 owner ruling uses content groups because verified subject identity was unavailable. Its reported groups can include multiple related videos, and subject separation across splits remains unverified.

CASIA begins with selected 112 × 112 PNGs and uses cubic resizing to canonical RGB 256 × 256. MSU and SiW use sequential video decoding, SCRFD at 320 pixels and threshold 0.50, largest-face selection and a 1.25× square crop with zero padding. Failed detections are excluded according to the preprocessing contract. The caches and auxiliary arrays have recorded accounting and hashes. The dataset inventory counts usable frames and canonical videos. Attack macros harmonize categories across datasets, while raw labels retain dataset-specific attack identity.

TRAIN has 5,629 live and 8,838 real spoof frames. VAL has 3,121 usable frames and 391 videos. TEST contains 3,027 frames, of which 1,191 are bona fide and 1,836 are spoof. Multiple frames can contribute to the same video. T33 retains the additional attack and population inventories.

The pair-based generators consume the frozen TRAIN pair manifest. DSDG export instead uses a seeded latent stream. For learned methods, each bank binds to a terminal generator checkpoint from the matching seed. Each augmented detector uses its own seed’s bank. VAL attaches a selected checkpoint and threshold to the detector run identity. M11 binds the matching checkpoint hash and exact hexadecimal threshold to one TEST evaluation. E00 starts at detector training and uses real data only.

{{T01}}
{{F01}}
{{F02}}

# 4. Mathematical Background and Evaluation Metrics

The equations reformulate the frozen implementation. The positive class is spoof (1) and the negative class is bona fide (0). At threshold $t$ in [0,1], scores at or above $t$ predict spoof. The frame logit $z_i$ is a real scalar. The canonical video key is the pair (dataset, video ID). Its score is the arithmetic mean of valid frame probabilities with consistent labels and metadata.

@eq gpatbench/downstream/metrics.py#aggregate_video_scores|p_i=\frac{1}{1+\exp(-z_i)},\qquad p_v=\frac{1}{N_v}\sum_{i=1}^{N_v}p_i

$N_v$ counts frames in video $v$. TP counts attacks detected. FN counts attacks accepted as bona fide. TN counts bona fide accepted and FP counts bona fide rejected. All counts in each equation use the same evaluation unit and operating point.

{{F31}}

APCER and BPCER normalize errors by the respective true class totals. ACER weights both classes equally. Thus APCER is the fraction of attacks incorrectly accepted as bona fide.

@eq gpatbench/downstream/metrics.py| \mathrm{APCER}=\frac{\mathrm{FN}}{\mathrm{TP}+\mathrm{FN}},\qquad \mathrm{BPCER}=\frac{\mathrm{FP}}{\mathrm{TN}+\mathrm{FP}}
@eq gpatbench/downstream/metrics.py| \mathrm{ACER}=\frac{\mathrm{APCER}+\mathrm{BPCER}}{2}

Accuracy weights correct assignments by their counts. Balanced accuracy averages the two class recall rates. Substituting TPR and TNR as complements of APCER and BPCER gives one minus ACER.

@eq gpatbench/downstream/metrics.py| \mathrm{Accuracy}=\frac{\mathrm{TP}+\mathrm{TN}}{\mathrm{TP}+\mathrm{TN}+\mathrm{FP}+\mathrm{FN}}
@eq gpatbench/downstream/metrics.py| \mathrm{BalancedAccuracy}=\frac{\mathrm{TPR}+\mathrm{TNR}}{2}=1-\mathrm{ACER}

Precision measures the fraction of predicted spoofs that are attacks. Recall is the fraction of attacks detected. They are explanatory quantities. The evaluator reports spoof F1 from integer counts, obtained by simplifying the harmonic mean wherever defined.

@eq gpatbench/downstream/metrics.py| \mathrm{Precision}=\frac{\mathrm{TP}}{\mathrm{TP}+\mathrm{FP}},\qquad \mathrm{Recall}=\frac{\mathrm{TP}}{\mathrm{TP}+\mathrm{FN}}
@eq gpatbench/downstream/metrics.py| F_1=\frac{2\,\mathrm{Precision}\,\mathrm{Recall}}{\mathrm{Precision}+\mathrm{Recall}}=\frac{2\mathrm{TP}}{2\mathrm{TP}+\mathrm{FP}+\mathrm{FN}}

The ROC has FPR on the horizontal axis and TPR on the vertical axis. Each point comes from one threshold. AUC uses the exact Mann–Whitney proportion of ordered spoof/live pairs with half credit for ties. Indices in the double sum cover all spoof and bona fide units respectively. The indicator is 1 if its predicate holds.

@eq gpatbench/downstream/metrics.py| \mathrm{TPR}=1-\mathrm{APCER},\qquad \mathrm{FPR}=\mathrm{BPCER},\qquad \mathrm{TNR}=1-\mathrm{BPCER}
@eq gpatbench/downstream/metrics.py| \mathrm{AUC}=\frac{\sum_{i=1}^{n_+}\sum_{j=1}^{n_-}(\mathbf{1}[p_i^+>p_j^-]+\tfrac12\mathbf{1}[p_i^+=p_j^-])}{n_+n_-}

Let $q_1<\cdots<q_m$ be the distinct observed scores. The threshold candidates contain the endpoints and successive midpoints. TEST ACER uses the threshold frozen on VAL. EER summarizes the crossing in the evaluated score distribution. An exact crossing uses the shared rate. Otherwise interpolate between the adjacent negative and positive differences $d_i,d_{i+1}$. The interpolation weight $w$ is from 0 to 1. The R3 no-crossing policy gives N/A with reason and blocks reporting. The EER crossing threshold is separate from the VAL operating point.

@eq gpatbench/downstream/metrics.py#threshold_candidates| \mathcal{T}=\{0,1\}\cup\left\{\frac{q_i+q_{i+1}}{2}:1\le i<m\right\}
@eq gpatbench/downstream/metrics.py| d_i=\mathrm{APCER}(t_i)-\mathrm{BPCER}(t_i),\qquad w=\frac{-d_i}{d_{i+1}-d_i}
@eq gpatbench/downstream/metrics.py| \mathrm{EER}=(1-w)\mathrm{APCER}(t_i)+w\mathrm{APCER}(t_{i+1})

TPR at FPR 1% or 5% is the greatest attainable TPR among qualifying candidates. The evaluator uses exact comparisons, applies no interpolation and returns N/A if none qualifies. With 149 bona fide TEST videos these limits allow at most one and seven false positives respectively.

@eq gpatbench/downstream/metrics.py| \mathrm{TPR}@\mathrm{FPR}\le c=\max_{t\in\mathcal{T}:\,\mathrm{FPR}(t)\le c}\mathrm{TPR}(t),\qquad c\in\{0.01,0.05\}

Dataset ACER uses the pooled VAL threshold and dataset-specific class counts. Dataset AUC restricts pair comparisons to the dataset. Missing classes lead to undefined metrics with explicit reason. Macro APCER restricts the denominator $n_a$ to spoof videos in category $a$. D10 requires every SiW-Mv2 spoof to have exactly one eligible raw token constant over frames and consistent with its macro. A coverage failure invalidates the raw-14 table. A token with zero support is N/A with the absent-in-split reason.

@eq configs/amendments/m8_downstream_evaluator_contract.yaml#D10_RAW_TYPE_COVERAGE_V1| \mathrm{APCER}_a=\frac{\mathrm{FN}_a}{n_a}

The mean and sample SD describe metrics $x_i$ across detector seeds 42, 1337 and 2026. SD measures between-seed spread. A percentage-point change is a difference of two rates expressed on the 0–100 scale.

@eq outputs/audit/M11_TEST/report/REPORT_MANIFEST.json| \bar{x}=\frac{1}{n}\sum_{i=1}^{n}x_i,\qquad s=\sqrt{\frac{\sum_{i=1}^{n}(x_i-\bar{x})^2}{n-1}},\qquad n=3

The bootstrap uses 10,000 cluster replicates per detector and metric (pooled video ACER or AUC). It samples separately within CASIA-FASD, MSU-MFSD and SiW-Mv2, in that order, with replacement and with the original number of clusters. All videos in a cluster travel together and repeat on duplicate draws. CASIA and MSU use subject IDs, SiW-Mv2 content groups as a proxy. Clusters are sorted by UTF-8 ID. PCG64 receives the SHA256 digest of the domain gpatbench.m11.bootstrap.v1|group|seed|metric as an unsigned big-endian integer. $Q$ is the float64 Type-7 linear quantile. Invalid or missing cluster identity and undefined replicates invalidate the respective interval under the frozen rules. A bootstrap CI describes cohort resampling for a fixed detector, threshold and seed.

@eq outputs/audit/M11_TEST/M11_TEST_EVALUATION_CLOSURE.json#bootstrap| \mathrm{CI}_{95}=\left[Q_{0.025}(x^{*}_1,\ldots,x^{*}_{10000}),\,Q_{0.975}(x^{*}_1,\ldots,x^{*}_{10000})\right]

Frame-level errors, accuracy, balanced accuracy and F1 use the frozen video threshold with frame counts. Frame AUC and EER use the frame score distribution. Frames share video content and acquisition conditions. R4 makes these figures diagnostic, with video metrics primary.

# 5. Previous-Work Methodological Review

Equations in this chapter are labeled implementation reformulations. Numbering belongs to this report. The references and method source registry identify the primary papers and pinned source.

## E00 · Real-only control

E00 draws from 5,629 bona fide and 8,838 spoof TRAIN frames. Each balanced batch contains 32 real live and 32 real spoof images. The common single-logit ResNet-18, training schedule and video-based VAL rules apply. There is no generator or synthetic bank. E00 is the reference for matched-seed differences shown in T12–T20.

## E01 · FAS-Aug

Cai et al. model capture and recapture artifacts through eight pinned image-space operators. The benchmark supplies 256 × 256 RGB uint8 target-live images. The source-spoof side of the pair is unused. The operators are color diversity, color distortion, reflection, blue-noise halftone, moiré, SFC halftone, hand trembling and low resolution. Assignment is round-robin in frozen pair order. The magnitude level $k$ is an integer from 0 to 9, and $a,b$ are the operator bounds documented in T04. The per-pair RNG uses the SHA256 digest of pair ID concatenated with the decimal seed, interpreted as big-endian. Texture names are ordered lexicographically by UTF-8.

@eq methods/fas_aug/e01.py#magnitude_for_level| \ell=\frac{k}{9},\qquad m=a+\ell(b-a),\qquad s_{\mathrm{pair}}=\operatorname{SHA256}(\mathrm{pairID}\Vert\mathrm{seed})\bmod 2^{31}

The pinned toolkit blends target and texture for reflection, blue-noise halftone and moiré. SFC blends a resized halftone computed from the target. Here $U,V$ are equally sized image arrays with channel values from 0 to 255, and $\alpha$ is the sampled blend strength. The equation describes pre-quantization values. Motion blur uses a normalized directional line kernel, and low-resolution augmentation shrinks and enlarges the target with sampled interpolation modes.

@eq third_party/source_pins.json#sources.fas_aug| I_{\mathrm{blend}}=(1-\alpha)U+\alpha V

Level zero invokes the official unchanged-image branch. The 857, 872 and 889 level-zero outputs by seed retain the benchmark spoof label. The family closure records three cross-environment hand-trembling differences of at most one least significant bit among 72 qualification outputs. Production replay evidence is scoped to the pinned environment.

## E02 · Frequency Substitution

Huang, Zhang and Wang motivate frequency-based spoof augmentation. The benchmark specifies its own 256 × 256 paired FFT substitution. For each RGB channel a shifted FFT yields nonnegative source and target amplitudes $A_s,A_t$ and target phase $\phi_t$ in radians. A block is eligible if at least 75% of its 16 × 16 bins fall within radius 0.20–0.50 of normalized frequency. The 159 eligible blocks yield 40 draws without replacement by round-half-up of one quarter. PCG64 uses a namespace-bound SHA256 digest of pair ID and seed. The mask $M$ is the selected set expanded by its pixelwise conjugate counterpart. The bank retains selected blocks and summary support diagnostics. The operator excludes the in-memory dense edit mask from its metadata.

@eq methods/freq_sub/e02.py| A_m=(1-M)A_t+MA_s,\qquad I_m=\operatorname{clip}_{[0,255]}\!\left(\Re\left[\mathcal{F}^{-1}(\operatorname{ifftshift}(A_me^{\mathrm{i}\phi_t}))\right]\right)

## E03 · STDN

Liu, Stehouwer and Liu develop a learned trace estimator with adversarial live and spoof branches. The pinned TensorFlow predecessor supplies the generator and discriminators. The benchmark uses canonical crops, iBUG-68 landmarks and deterministic TRAIN/VAL parser streams. From image $I$ it estimates multiplicative channel scale $s$, additive channel bias $b$, low-resolution component $C$ and full-resolution residual $T$. It reconstructs a live image by subtracting these terms, while bank generation adds a geometrically warped spoof trace to target live.

@eq third_party/source_pins.json#sources.stdn| I_{\mathrm{live}}=(1-s)I-b-\operatorname{resize}(C)-T

$L_{\mathrm{esr}}$ is absolute response-map regression to −1 (live) and +1 (spoof). $L_{\mathrm{gan}}$ sums least-squares fake-to-real errors across three discriminator scales for live reconstruction and spoof synthesis. $R_l,R_s$ penalize all four trace tensors toward zero for live and spoof separately. Auxiliary hard samples contribute another response loss and a trace reconstruction penalty $L_{\mathrm{pixel}}$. The multiplier $\gamma$ equals 0 on the attenuated hard-trace branch and 0.1 on the synthesis branch. The discriminator sums real-to-one and fake-to-zero squared losses across scales, divided by four. The configured batch is two per branch, with 50 epochs and 2,000 steps per epoch. The terminal checkpoint is retained and separate VAL losses are diagnostic.

@eq third_party/source_pins.json#sources.stdn| L_{\mathrm{gen}}=50L_{\mathrm{esr}}+L_{\mathrm{gan}}+10R_l+10^{-4}R_s+5L_{\mathrm{esr,aux}}+\gamma L_{\mathrm{pixel}}

## E04 · Physics-STD · CONTROLLED_ADAPTATION

Liu and Liu model spoof formation as additive changes plus spatial occlusion. The benchmark reconstructs a TensorFlow generator for additive components B, C and T, depth and an inpainting mask. RGB source and target tensors of shape 1 × 256 × 256 × 3 use float32 pixels scaled to [0,1]. Per-pair bank export uses inference-mode batch normalization with stored moving means and variances. The warp $W$ maps the source and trace components using the same 140-point-derived offsets. The scalar mask $P$ broadcasts over RGB and all displayed image terms are aligned at full resolution. The export truncates clipped positive values to uint8.

@eq methods/physics_std/trace_transfer.py#synthesis| I_s=(1-WP)[I_l+WB+WC+WT]+(WP)(WI_{\mathrm{src}})
@eq methods/physics_std/bank_adapter.py| I_{\mathrm{PNG}}=\operatorname{uint8}(255\operatorname{clip}_{[0,1]}(I_s))

Controlled live depth targets use a fixed 3DDFA-V2 mesh, visible-surface rasterization and sample-specific depth normalization over mesh vertices. The resized depth target is 32 × 32. Spoof depth targets are zero. The 140-point list begins with 68 landmark anchors and adds 72 farthest-point samples. It is fixed across seeds.

@eq configs/methods/e04_physics_std.yaml#controlled_reconstruction| z'=\frac{z-z_{\min}}{z_{\max}-z_{\min}}

Training uses 150,000 iterations with batch 8. The initial learning rate is 0.00005, divided by 10 every 45,000 iterations. The first generator step uses absolute depth error scaled by 1/1024, least-squares adversarial loss, a mask loss with additive threshold 0.1, and squared trace regularization on B, C, T and P. The hard-sample step uses absolute trace error and depth suppression. The discriminator uses scale-wise squared real-to-one and fake-to-zero errors. The weighted compositions below are from the code and correspond to the config’s references to paper equations 23 and 24.

@eq methods/physics_std/losses.py#objectives| L_{G,1}=100L_{\mathrm{depth}}+5L_G+L_P+10^{-4}L_R,\qquad L_{G,3}=10L_S+L_H

**SOURCE NOT SUFFICIENT FOR FORMAL RECONSTRUCTION.** The exact original native inference graph and author-selected 140-point list were unavailable to the benchmark. The replacement depth and geometry prepass, fixed vertex set, resolved training graph, moving-statistics inference and predecessor-style PNG export determine this adaptation. Those choices can affect trace location and amplitude and are part of the interpretation of the observed E04 performance.

## E05 · PCGAN

Jung et al. describe content/artifact conversion. The benchmark uses the owner-resolved style-modulated architecture, image and patch discriminators, and blur operator. It trains paired 256-pixel images for 4,000 iterations with batch 1. The generator blends target content with source artifact representation. $S,L$ denote source spoof and target live. $R,X$ denote reconstruction and conversion. $B$ is the frozen blur. The unsquared image norm spans channels and spatial axes before averaging over samples. $D$ and $D_p$ return unrestricted logits for images and source-conditioned patches. The softplus function is denoted sp.

@eq methods/pcgan/training_losses.py#generator_losses| L_G=\mathbb{E}\|S-R\|_2+\mathbb{E}\|B(L)-B(X)\|_2+\mathbb{E}[\operatorname{sp}(-D(R))+\operatorname{sp}(-D(X))]+\mathbb{E}\operatorname{sp}(-D_p(X\mid S))
@eq methods/pcgan/training_losses.py#discriminator_losses| L_D=L_{\mathrm{real}}+\tfrac12L_{\mathrm{rec}}^D+\tfrac12L_{\mathrm{mix}}^D+L_{\mathrm{patch,real}}+L_{\mathrm{patch,fake}}

The real-image term averages negative-logit softplus for source and target, and both image fake terms use positive-logit softplus. The patch branch applies negative-logit softplus to source patches and positive-logit softplus to mixed patches against source references. T04 and the source traceability file document the reconstruction settings.

Seed 1337 has median per-image pixel SD 5.09 and 1,249 rows sharing coarse luminance signatures in 288 groups. All 8,838 exact pixel hashes are distinct. Low dispersion and coarse clustering document near-collapse. The owner retained the complete bank because RAW-MATCHED prespecifies counts and includes all admitted outputs. Seed 1337 also changes detector initialization, sampling and fitting. E00’s worst seed is likewise 1337. The data cannot identify the bank property as the cause of the seed’s TEST outcome.

## E06b · DSDG-NATIVE

**B_NATIVE_FULL_SECONDARY.** Native training uses same-subject CASIA/MSU live partners and the two attack macros supported by the native TRAIN set. The variational generator separates live, spoof and artifact latent factors, then decodes their concatenation into a six-channel reconstruction of the spoof and live views. LightCNN supplies normalized identity features from grayscale 128 × 128 inputs. It supports reconstruction consistency and the same-subject identity pair term. The benchmark uses 200 epochs and effective batch size 240 with qualified microbatch execution preserving global statistics.

## E06c · DSDG-BIN-IDFREE

**A_FAIR_COMMON_IDENTITY_FREE.** The benchmark uses the common identity-free TRAIN pairing, a one-class spoof-type head under the binary adaptation, with a degenerate classification loss, and zero weight for matching identities across reconstructed pairs. Per-image identity preservation remains. Both DSDG exports use their seed-bound epoch-200 generator with a seeded Gaussian stream in batches of 100 and latent width 128. The spoof output slice is retained and the final batch is truncated at 8,838 outputs with stream IDs and null source-pair lineage.

In the code reformulation below $L_{\mathrm{rec}}$ is the reconstruction loss divided by two. $K$ is the average of the three mean KL terms. $M$ is the mean absolute difference of live and spoof latent batch means. $I$ averages the two normalized LightCNN reconstruction consistency terms. $P$ compares LightCNN features between reconstructions. $C$ is the supervised criterion and $O$ is the absolute batch-average inner product of artifact and spoof codes. The warmup multiplier $w=0.01$ for epoch index below 2, and is 1 thereafter. $\lambda_p=5$ for E06b and 0 for E06c.

@eq methods/dsdg/training_graph.py#total_loss| L=L_{\mathrm{rec}}+w(K+50M+1000I+\lambda_pP+10C+O)

{{T03}}

# 6. Generator Training and Reproducibility

Fifteen terminal generators cover five learned methods at three seeds. E01 and E02 have non-learned generation recipes. Learned checkpoints are terminal states under their contracts. T05 records terminal identities and time. T30 retains recorded completion telemetry and diagnostics. T26 provides all published aggregate series used by F05. STDN includes VAL losses. E04 contributes the 100 recorded blocks of 1,500 iterations per seed from its completion records. The full per-iteration log is identified by hash and path in each source record.

The replay records bind the method, seed, input and execution environment. Byte and pixel comparisons use each replay’s documented scope. Pixel replay establishes deterministic execution in that scope. It gives no estimate of image realism or downstream utility. PCGAN’s archived S7 exception and retry remain discoverable in the inventory.

{{T04}}
{{T05}}
{{F05}}

# 7. Synthetic-Bank Generation and Diagnostics

Each RAW-MATCHED bank has 8,838 outputs and zero generation failures. Pair-based methods retain frozen pair lineage and DSDG retains stream lineage. T06 links all banks to their manifest hashes. T07 presents recorded diagnostics and replay status. Historical readiness statements in the method ledger precede the completed bank closures.

The lower PCGAN per-image dispersion describes limited local contrast. E04’s clipping and truncation are part of the approved output. Distinct hashes establish exact pixel differences, while coarse luminance groups capture approximate resemblance.

{{T06}}
{{T07}}
{{T34}}
{{F04}}
{{F06}}

# 8. Downstream Detector Training

The evaluator is torchvision ResNet-18 initialized with ImageNet1K V1 and a single binary logit. Training uses canonical faces and sets the input size to 224. The frozen augmentations include random crop, horizontal flip and bounded color jitter. VAL and TEST use full bicubic resizing. Real-only batches contain 32 live and 32 real spoof images. Augmented batches contain 32 live, 16 real spoof and 16 synthetic spoof images. AdamW uses initial backbone and head learning rates 0.0001 and 0.0005 with weight decay 0.0001. Three warmup epochs precede cosine decay to 0.000001. Forty epochs of 175 steps yield 7,000 scheduled steps. Norm clipping is at 1.0. Deterministic CUDA FP16 AMP and GradScaler distinguish applied optimizer updates from skipped updates.

T09 preserves detector wall time and the observed peak process GPU memory from the host samples. Fifteen-second sampling can miss shorter spikes. The epoch export includes loss, gradient summaries, learning rates, loss scales and VAL results.

{{T08}}
{{T09}}
{{F07}}
{{F30}}

# 9. VAL Checkpoint and Threshold Selection

The evaluator minimizes video ACER at each epoch using the frozen candidate set and resolves ACER ties by proximity to 0.5. A further unresolved tie fails closed. The selected checkpoint is the one with lowest VAL ACER, then highest VAL video AUC, then earliest epoch. It carries the threshold chosen at that epoch. T10 includes the exact hex identity and checkpoint hash in its export. Selected VAL EER is **NOT RECORDED** in the archived epoch and selection records.

{{T10}}
{{T11}}
{{F08}}
{{F09}}
{{F10}}

# 10. Final TEST Evaluation Results

The active M11 previous-work authority bound each checkpoint and threshold before TEST. It used the deterministic VAL-matched FP16 autocast protocol, converting logits to float before score evaluation. Both independent result audits passed. Each evaluation covers 379 videos and 3,027 frames. T13 includes the corresponding TP, TN, FP and FN.

Rates are shown as percentages unless marked as fractions or percentage points. Lower ACER, APCER, BPCER and EER indicate fewer errors. Higher AUC, accuracy, balanced accuracy, F1 and TPR indicate better performance under the given metric. Mean ± SD summarizes three seeds with sample SD. The bootstrap intervals annotate individual detectors. Machine exports contain decimal fractions and exact rationals where available.

{{T12}}
{{T13}}
{{T14}}
{{F11}}
{{F12}}
{{F13}}
{{F14}}
{{F15}}
{{F16}}
{{F26}}
{{F27}}

# 11. Cross-Method Comparisons

{{comparisons}}

E02’s higher APCER and lower BPCER describe a different threshold balance from E01. AUC counts pair ordering across thresholds. E06c has the lowest common-track ACER and a lower mean AUC than E01, E02, E03 and E05. A single misranked video can reverse many pairs while contributing one threshold error. The analysis did not inspect per-video score outliers.

{{T20}}
{{F17}}
{{F18}}
{{F19}}

# 12. Dataset-Wise Analysis

CASIA-FASD has 84 TEST videos across seven subjects and AUC 1.000 across all 24 evaluations. Some detectors have nonzero ACER because perfect ranking permits errors at a fixed pooled threshold. MSU-MFSD has 40 videos across five subjects. E03 has zero mean MSU ACER. E01’s MSU mean is 5.0%, with zero errors on CASIA. SiW-Mv2 contributes 255 videos. E06c’s approximately 0.79% mean ACER is the lowest common-track SiW-Mv2 mean. Its MSU mean is approximately 2.78%. Shared thresholds, small cohorts and attack composition constrain the comparisons.

{{T16}}
{{F20}}
{{F21}}

# 13. Attack-Wise Analysis

The six macro denominators are makeup 20, mask_2d 2, mask_3d 29, partial 51, print 72 and replay 56. Zero 2-D-mask errors cover two videos per run. Across seeds, E04 misses 6/60 makeup and 6/168 replay macro observations, with the same cohort reused by each detector. Within SiW-Mv2, Makeup_Cosmetic and Replay account for several misses and have eight and 15 videos respectively. Raw-type denominators range from two to 27. T28 preserves their exact counts and statuses.

{{T17}}
{{T18}}
{{F22}}
{{F23}}

# 14. Seed Variability and Bootstrap Uncertainty

Across-seed spread jointly captures initialization, sample order and bank identity, with two degrees of freedom for the SD. Bootstrap intervals quantify cohort-resampling variation for each fixed detector. The seven ACER intervals for the common track plus reference share a common region at each seed. Some AUC intervals do not intersect, including E01 and E04 at seed 1337. Neither pattern itself is a comparative test. CASIA and MSU have few subject clusters and SiW-Mv2 uses a content-group proxy.

{{T15}}
{{F24}}
{{F25}}

# 15. Statistical and Scientific Interpretation

A single missed spoof changes pooled ACER by about 0.217 percentage points. A single rejected bona fide changes it by about 0.336 percentage points. The observed detectors produce between 2 and 12 errors among 379 videos. Six VAL selections reach zero ACER. At saturation the tie rule may materially affect calibration transfer to TEST. AUC, EER and frozen-threshold measures therefore describe different aspects of the same scores.

Frame and video metrics refer to different units. Averaging probabilities can absorb isolated frame errors. E06c’s frame mean ACER is approximately 1.51%, and its video mean is 0.92%. The number of frames gives no measure of independent videos or subjects.

{{T19}}
{{F28}}

# 16. Limitations and Threats to Validity

The experiment uses a single pooled split, one architecture and the frozen RAW-MATCHED view. The data sizes and attack denominators are uneven. The three seeds couple bank and detector effects. Paper fidelity varies with method and implementation. The completed TEST results are available to the project, so future decisions based on these outcomes risk evaluation contamination. The M12 archive documents the distinction between descriptive analysis and an untouched evaluation.

{{T23}}

# 17. Research Conclusions

E06c, E02 and E01 record numerically lower ACER than E00 at each matched seed. Physics-STD (CONTROLLED_ADAPTATION) is numerically higher at each seed. Small threshold-error counts, differences in AUC ordering, dataset trade-offs and per-seed uncertainty support a descriptive reading. No significance test was authorized. The M12 design and evaluation-authority drafts retain their pending and inactive status.

# 18. Reproducibility and Scientific Provenance

The source snapshot is bec9331b68eb204983f6d2b7b81257cd6ae5d741. M10 closed at aba69097b2dd8291263c48a1317767332c696fa6. M11 closed at 01b2b982103fa1e59c6ca48b62ba8eee1f283aa0. M11’s backup was recorded at 0c6df42fb54a850f4399ac7c92bf59f6a5d03698. The provenance registry binds paths to this snapshot and SHA256. Original M11 table IDs remain in the source filenames. The M12 archive preserves original files, including both inactive drafts and their configurations.

Both report formats use the same numeric data, figure files, table formatting and equations. The archive and numeric checks run independently of document generation. Rebuild instructions accompany the outputs.

{{T24}}

# 19. References

1. Cai, R., Soh, C., Yu, Z., Li, H., Yang, W., and Kot, A. Towards Data-Centric Face Anti-Spoofing: Improving Cross-domain Generalization via Physics-based Data Synthesis. IJCV 133, 2025. [Primary paper](https://arxiv.org/abs/2409.03501).
2. Huang, Y., Zhang, W., and Wang, J. Deep Frequent Spatial Temporal Learning for Face Anti-Spoofing. 2020. [Primary paper](https://arxiv.org/abs/2002.03723).
3. Liu, Y., Stehouwer, J., and Liu, X. On Disentangling Spoof Trace for Generic Face Anti-Spoofing. ECCV 2020. [Primary paper](https://www.ecva.net/papers/eccv_2020/papers_ECCV/html/3004_ECCV_2020_paper.php).
4. Liu, Y., and Liu, X. Physics-Guided Spoof Trace Disentanglement for Generic Face Anti-Spoofing. [Primary paper DOI](https://doi.org/10.1109/TPAMI.2022.3176387).
5. Jung, S., Jeong, Y., Kim, M., Min, J., Yoo, Y., and Choi, J. Domain-generalizable Face Anti-Spoofing with Patch-based Multi-tasking and Artifact Pattern Conversion. Pattern Recognition, article 113640, 2026. [Publisher DOI](https://doi.org/10.1016/j.patcog.2026.113640).
6. Wu, H., Zen, D., Hu, Y., Shi, H., and Mei, T. Dual Spoof Disentanglement Generation for Face Anti-spoofing with Depth Uncertainty Learning. 2021 preprint. [Primary paper](https://arxiv.org/abs/2112.00568).
7. GPAT-TransferBench v1.0 Frozen Specification, §§7–18, the M8 contract, M10 decisions, M11 R1–R7 and milestone closures. T24 and the provenance registry give paths.

# 20. Technical Appendices

## Descriptive cross-track appendix

E06b and E06c jointly change training population, pairing, supervision and regularization. T21 and F29 document the owner-approved contrast. The observed differences cannot estimate any one factor separately.

{{T21}}
{{F29}}

## Source exports and missing data

The report previews high-volume tables. The full CSVs and corresponding workbook sheets preserve detailed records at source precision. Absent fields are **NOT RECORDED** and structurally inapplicable fields are N/A.

{{missing}}
{{T22}}
{{T25}}
{{T26}}
{{T27}}
{{T28}}
{{T29}}
{{T30}}
{{T31}}
{{T32}}
{{T33}}
