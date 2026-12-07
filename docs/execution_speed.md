# Investigate enlargement memory and speed

The accepted INT8 model and the original tiled image renderer remain the comparison baseline. These tools measure synthetic inputs and test new execution schedules. They do not train models, change boot files, access photographs, or flash firmware. Full application integration waits for memory, speed and numerical checks.

## Camera measurements

The default `measure` command now restores the reference benchmark: one enlargement prediction through the supported wrapper and one compact final report. The existing PowerShell runner's `-Action Measure` uses this default. It does not run the feature extractor, isolated convolution files or native-parent experiments. Those remain available through the Python CLI's explicit `--suite` option after reference reporting is reliable.

The compact report retains completion status, model verification, timing, arena size, heap free after loading and cleanup, and callback dtype/item size. It omits large sample lists, memory-history lists and duplicate partial reports. Prediction and input-fill calculations are unchanged. No paced transport was introduced. Model files and firmware are unchanged.


`python -m tinysr.evaluation.execution_review prepare --review REVIEW --output PROFILES` cuts seven small convolution probes from the reviewed enlargement file. Four contain all original output filters; three contain its first 16 filters. Every selected filter retains all 64 input channels, original weights, bias and quantization. This is output-channel scheduling research, not a grouped-convolution architecture. Each stage uses the geometry it would have inside an 8-pixel enlargement window.

The probes retain their original operator versions and write deterministic synthetic-input witnesses from reference and optimized desktop kernels. A 64-element sample can distinguish some numerical paths, but cannot establish whole-output equivalence or identify the compiled ARM kernel conclusively.

`install --profiles PROFILES --root CAMERA_DRIVE` stops the resident app and copies only verified new benchmark files. It requires `.openmv_disk`, space for all new files and a 256 KiB reserve. Different existing bytes cause refusal. It deletes no existing models, photographs or application files. Unplug and reconnect after installation so the device sees the filesystem changes.

`measure --suite --review REVIEW --profiles PROFILES --output OUTPUT` performs these experiments:

1. One ordinary enlargement call using the installed 20-pixel component
2. On newer firmware, the ordinary feature call with its raw callback
3. One call to each isolated convolution probe
4. On legacy firmware, guarded native-parent attempts after the supported profiles finish

Each probe loads its own model. Earlier logs appeared to show a reboot during the third prediction. Later single-call logs contained the tail of a report with `status: complete`, but its opening marker was missing. Lost console output is therefore a plausible explanation, and the earlier inference-crash interpretation is unproven. A soft reboot after a temporary script ends can be normal. A successful single-call pass does not establish that repeated inference is stable or that the full photo pipeline works. `--repeats 3` remains available for a later stability investigation; it should not be the first timing pass.

In the experimental suite, the probe sends a partial report after every successful prediction. The default reference instead sends one compact final report. The host immediately saves those timings in its results folder, then replaces the partial entry with the final report if it arrives. A soft reboot before the final report now stops measurement promptly and records failure together with any completed calls. It sends no further probes after that reboot. Earlier successful calls are retained as individual measurements; an incomplete case never becomes a successful benchmark. Reconnect the camera before another attempt.

The legacy native-parent interface is undocumented and experimental. If the firmware does not expose it, the result records that limitation and continues other tests. An unavailable interface is not proof that native integer execution is impossible. No memory addresses or arbitrary raw-memory access are used. If the parent also converts outputs, this experiment does not remove that conversion.

When raw output is available, the enlargement test separately times an explicit float copy and in-place scale/offset conversion. `output_ready_excluding_input_fill_ms` stops at output delivery, before this extra diagnostic conversion. `predict_excluding_input_fill_ms` includes callback work and must not be mistaken for pure kernel time. The first metric still includes binding overhead and any conversion performed before output delivery. The probe deliberately reports that pure kernel timing was not measured. Millisecond resolution may round small conversion costs to zero.

Profile reports contain the selected and original filter counts and total MACs. A call producing 16 channels does less work than one producing 256; it is not a 16-fold network speedup. All channel groups would still be required in an unchanged network. CPU/ARM kernel dispatch requires additional source/build or instrumented evidence; API names and timing alone do not prove dispatch.

The results and raw console remain in ignored local folders. Only `metrics_only.zip` is intended for sharing. These are synthetic outputs, not private image data. Optional native-path failures produce `diagnostics_complete_with_limits`; inspect individual cases. Communication failures still stop and retain partial results. Unplug and reconnect after measurement to restore the resident app.

## Native streaming reference

`tinysr/native/stream_head.cpp` is a portable C++17 host reference, not a camera firmware port and not an optimized CMSIS-NN kernel. It computes each convolution row once, retains three output rows per stage, caches one pre-shuffle convolution row, and produces the final correction in row order. Channel groups retain every input contribution and requantize only a complete accumulator. Original quantization parameters are read from the integer file; no recalibration occurs.

`models/stream_head.py` reads the four-convolution enlargement chain, compiles the host library with g++/clang++, and compares outputs. It supports reference double-rounding and single-rounding variants. Executed nonzero synthetic checks match TFLite reference integer kernels exactly with double rounding. Optimized desktop kernels can differ: one full-channel stress case reached 13 integer levels at the final correction. That discrepancy is a failed deployment gate, not a quality pass. Camera samples and later complete on-device output comparisons must establish the relevant rounding behavior before a native replacement is approved.

For nominal 128-pixel, 64-channel input, the reference schedule's row arrays total 585,728 bytes. That is a calculation checked against the same allocation formula, not measured camera peak RAM. It excludes input features, final output, weights, quantization arrays, object/allocator overhead, stack, Python and any optimized kernel scratch storage. The host wrapper still allocates the complete input and output. Group size changes calculation order; this implementation does not claim that grouping alone shrinks those row arrays.

A later ARM port should replace scalar convolution loops with an appropriate optimized kernel while preserving the numerical checks. It must account for kernel scratch space and original global padding. It is not part of the current physical camera measurements.

## Affine folding

The accepted residual head contains no nonlinear activation between enlargement convolutions, so an interior floating-point mapping can be represented by a 5x5 convolution producing 192 channels followed by an 8x pixel shuffle. This does not remove the original network's intermediate INT8 rounding or clipping equivalently.

An initial bias-only edge correction failed: padding removes input-dependent paths as well as bias contributions. `models/folded_head.py` therefore uses the derived interior filter and evaluates the original head on narrow strips at the true image edges. Nonzero FP64 synthetic checks include edges, corners and rectangular inputs. Input sides below five pixels are refused. The artifact retains the old head for these boundary strips; it is not a standalone cheap-head deployment file.

For C64 and 128-pixel input, the folded interior needs 5,033,164,800 MACs, compared with 52,546,240,512 for the original head. Adding the unchanged feature extractor gives about 25.0 GMAC before the boundary fallback. The original-head strip work is additional and is explicitly excluded from that estimate. Folding does not establish an integer speedup or trained-image quality preservation. A separately trained cheaper head remains the next option if numerical or device gates fail.

## Run on actual weights

`python -m tinysr.evaluation.execution_desktop --checkpoint CHECKPOINT --components REVIEW/components --output OUTPUT` derives the FP64 filter from the supplied checkpoint and verifies three synthetic feature geometries. Its saved `affine_head.pt` is a research artifact containing the border fallback, not a camera/library model.

Add `--native` to compile and compare the C++ reference, using the actual reviewed integer enlargement file. This optional step requires g++ or clang++. Reports show reference and optimized agreement independently, both rounding variants and several group sizes. No execution candidate is installed or promoted. The absence of a compiler does not prevent camera profiling or the floating-point folding experiment.

## Evidence boundary

Local checks use nonzero synthetic weights, including full C64/B16 geometry. Actual trained weights and hardware timings must come from the user-side runs. Desktop timings are not camera forecasts. The unchanged Unity quality comparison is independent of this work.

Primary references: [StreamNet](https://proceedings.neurips.cc/paper_files/paper/2023/file/7526508f11bbe0a123af62b9dab1fbe1-Paper-Conference.pdf), [LiteRT quantization specification](https://developers.google.com/edge/litert/conversion/tensorflow/quantization/quantization_spec), [CMSIS-NN convolution APIs](https://arm-software.github.io/CMSIS-NN/latest/group__NNConv.html).
