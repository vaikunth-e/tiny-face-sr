# Validation

## Camera viewer

The repository suite passed 75 checks. Two optional quality-screen checks were skipped because `spandrel` and `gdown` were unavailable. Viewer checks cover the shared still/stream API, startup cleanup, framebuffer validation, strict FPS accounting, and actual CPU C16 inference with an unchanged bicubic exterior.

A Tk window driven by a synthetic 30 FPS camera exercised preview, byte-identical JPEG capture, open, ROI selection, 4× C16 export and disconnect. It displayed about 30 FPS during that smoke check. The result isolates host UI behavior. Sustained QVGA throughput, physical capture and reconnect on an OpenMV and Windows execution remain to be verified with the [viewer benchmark](camera_viewer.md#measure-the-live-preview).

## SUPIR text initialization — v1.2.2

Eighteen targeted checks pass: six new CPU tensor-loading/factory checks, ten existing transport/setup checks and two inherited process/acquisition regressions. The new checks use a small untrained module and local safetensors fixture to verify exact retained tensor values, complete key/shape coverage, rejection of unsupported profiles, restoration after failures and the single-encoder contract.

The pinned upstream embedder and full-model loading order were inspected directly. The official SDXL safetensors header was inspected with bounded range reads and contains 390 OpenCLIP text tensors. A real OpenCLIP 2.17.1 architecture was constructed on the metadata-only device; all 390 nonvisual state keys and shapes match that header, without allocating pretrained model data or running inference. No full pretrained model inference, GPU execution or new camera quality evaluation is claimed. Earlier candidate results are preserved independently of this initialization fix.

## Download recovery — v1.2.1

Ten focused transport/setup tests pass. A real local HTTP server exercises interrupted responses, cross-invocation resume, invalid range handling, pinned SHA256 rejection, conflicting identity records, reuse of verified complete files, transient/permanent HTTP failures and writer locks. The weights-only setup check verifies installer skipping, import preflight and preservation of other model profiles.

Small live byte-range probes confirmed `206` responses and the requested offsets/totals at the pinned SUPIR mirror and SDXL publisher endpoints. These checks do not constitute a full checkpoint acquisition, Windows execution or pretrained inference. Existing v1.2.0 model workflow evidence below is inherited; new transport tests are scoped to the changed subsystem.

## Quality ceiling screen — v1.2.0

The full suite passes **56 tests**, including 13 new quality-screen checks. These cover a real forward pass through a small untrained HAT descriptor on irregular dimensions, source/ROI/background verification before reuse, candidate resumption, retained failures, three independent review criteria, explicit partial-candidate review, frozen candidate sets, locks, atomic acquisition/retry receipts, external process requests and identity records, validation-only known-reference scoring and private-field exclusion. Existing camera, baseline numerical, dataset and resume tests remain passing.

Official HAT/SUPIR folder metadata was inspected to verify fixed checkpoint file IDs and the sharper HAT filename. Both pinned upstream codebases were inspected; CodeFormer inference components and its native-coordinate helper behavior were checked locally, and SUPIR inference component imports were exercised. The import checks are separate from model construction and inference. The external setup commands run their own component checks before checkpoint acquisition.

No official pretrained forward pass or camera quality evaluation was performed as part of these implementation checks. The later [one-scene desktop comparisons](history/findings.md#desktop-quality-ceiling-review) provide separate CUDA and visual evidence.

## Reference experiment — v1.1.0

The full suite passes **43 tests**, including 11 new reference checks. These exercise full architecture parameter/key layout, strict EMA checkpoint selection using a compact untrained network, direct-RGB compositing, complete versus partial download publication, corrupted cache rejection, failed CUDA preflight receipts, inference-failure packaging, six-pair review preparation and public export privacy. The existing 32 regressions remain passing.

A CPU convolution preflight executed successfully. Actual CUDA, official release-weight acquisition and official pretrained inference are deliberately pending on the execution machine. No camera images or full-capacity pretrained evaluations were run here. Generated images and untrained small networks are software witnesses, not a quality baseline.

The patch is prepared against the source tree corresponding to the reported cleaned v1.0.0 baseline. The upstream BasicSR license accompanies the adapted source. Metrics and cached artifacts are created under ignored work directories.

## Migration baseline — v1.0.0

## Executed migration checks

- **32 behavioral tests passed** using generated, nonprivate image data
- All nine distributed artifact hashes and byte lengths verified against the registry
- Exact equality of every learned tensor in all three cleaned PyTorch checkpoints against the recovered originals
- Metadata allowlist verified for distribution checkpoints; no optimizer, run identity, environment or private chronology remains
- PyTorch versus FP32 TFLite parity passed for all widths on black, midgray and seeded random non-face witnesses
- Maximum absolute normalized-residual differences were below **0.0000006**; INT8 execution and tensor contracts also passed
- Real INT8 baseline comparison produced nine tiles per model on a generated 140×140 ROI and preserved the raw desktop exterior exactly
- Automatic face, no-face, manual bypass and bicubic-only camera flows executed under a simulated OpenMV runtime
- Transfer fragmentation, corruption, duplicate starts and premature completion checks exercised
- Review wins/ties/losses, direct model pairs, missing rows and aggregate privacy exports checked
- Dataset membership confirmed: 5,000/20,000 nested training pools, common 100 validation and 100 reserved test IDs
- Four-update synthetic CPU training matched resumed versus uninterrupted learned tensors exactly; changed resume identity was rejected and a missing best-checkpoint derivative was recoverable
- PixelShuffle/DepthToSpace head channel ordering and Haar stump/tree rejection tested independently of TensorFlow
- Desktop source parsed; generated automatic/manual/bicubic/resource programs compiled
- Editable installation, command help, model audit and dataset audit executed
- Fresh Git clone independently passed the same 32 tests
- Wheel build succeeded and included maintained device sources plus shared geometry

These are software migration checks. They are not new real-camera quality results or substantive model-training outcomes. Integer stress-witness deviations are diagnostic observations, not an INT8 perceptual-quality gate.

## Distribution checks

The release tree is reviewed for private prose, dates, local paths, individual hardware inventories, image-derived fingerprints and unwanted artifacts. Checkpoint metadata is structurally checked rather than relying on text searches alone. The release archive excludes caches, installed package metadata, work/results directories, private source archives and inherited context files. Public text has no original personal timeline.

The initial Git commit uses a neutral project identity and synthetic epoch metadata, with no imported personal history or remote configuration. Source and device assets are included in one normal working repository. The archive uses neutral fixed entry timestamps, which do not represent development activity.

## Pending execution gates

- Physical RT1062 revalidation of the refactored commands and APIs
- Full same-frame automatic/no-face integration on actual hardware
- Repeated-capture memory recovery and fragmentation measurements
- Actual CUDA training and CUDA resume behavior in this revision
- New TensorFlow export execution, representative calibration and subsequent camera loading
- Installation across all advertised dependency ranges and operating systems
- New quality-screen pretrained candidate execution and held-out visual evaluation

Historical physical measurements remain attached to predecessor versions in `history/findings.md`. They are not automatically transferred to this refactored release. No firmware, camera filesystem or existing local image dataset was changed during migration.
