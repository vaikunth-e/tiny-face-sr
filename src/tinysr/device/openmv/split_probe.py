# this temporary program measures one component without opening camera photos
import gc
import os
import sys
import time
import ml
import json as ujson
import hashlib as uhashlib
import binascii as ubinascii

settings = __SETTINGS__


def memory(stage):
    return {"stage": stage, "python_heap_free_bytes": gc.mem_free(),
            "python_heap_allocated_bytes": gc.mem_alloc()}


report = {"run_id": settings["run_id"], "component": settings["component"],
          "status": "failed", "stage": "start", "stages": [],
          "predict_with_input_fill_ms": [], "input_fill_ms": [],
          "predict_excluding_input_fill_ms": [],
          "output_ready_excluding_input_fill_ms": [],
          "full_pipeline_measured": False, "image_quality_measured": False}
model = None
try:
    gc.collect()
    report["stages"].append(memory("before_load"))
    stats = os.statvfs("/")
    report["filesystem_free_bytes"] = stats[0] * stats[4]
    hasher = uhashlib.sha256()
    with open(settings["path"], "rb") as stream:
        while True:
            chunk = stream.read(4096)
            if not chunk:
                break
            hasher.update(chunk)
    if ubinascii.hexlify(hasher.digest()).decode() != settings["sha256"]:
        raise ValueError("Camera component checksum differs from the verified review")
    report["weights_verified"] = True
    report["stage"] = "loading"
    print("TINYSR_SPLIT_STAGE|loading " + settings["component"])
    started = time.ticks_ms()
    if settings["legacy_load_to_fb"]:
        report["loader_path"] = "legacy_load_to_fb"
        model = ml.Model(settings["path"], load_to_fb=True)
    else:
        # the current model wrapper no longer accepts the old framebuffer keyword
        report["loader_path"] = "firmware_default"
        model = ml.Model(settings["path"])
    report["load_ms"] = time.ticks_diff(time.ticks_ms(), started)
    report["model_bytes"] = int(model.len)
    report["reported_tensor_arena_bytes"] = int(model.ram)
    for key in ("input", "output"):
        expected = settings[key]
        actual_shape = getattr(model, key + "_shape")[0]
        if list(actual_shape) != expected["shape"] or getattr(model, key + "_dtype")[0] != "b":
            raise ValueError("Unexpected component tensor shape or dtype")
        if abs(getattr(model, key + "_scale")[0] - expected["scale"]) > 0.0000001:
            raise ValueError("Unexpected component quantization scale")
        if getattr(model, key + "_zero_point")[0] != expected["zero_point"]:
            raise ValueError("Unexpected component zero point")
    report["stages"].append(memory("after_load"))
    report["heap_free_after_load_bytes"] = gc.mem_free()

    class Fill:
        def __call__(self, destination, shape, dtype):
            begin = time.ticks_ms()
            for index in range(len(destination)):
                destination[index] = (index * 13 + 37) % 256
            self.elapsed = time.ticks_diff(time.ticks_ms(), begin)

    def inspect_output(current, inputs, outputs):
        report["call_to_output_ms"] = time.ticks_diff(time.ticks_ms(), started)
        value = outputs[0]
        # observe the firmware's real callback representation without copying its array
        itemsize = int(value.itemsize)
        elements = 1
        for dimension in settings["output"]["shape"]:
            elements *= dimension
        report["callback_output_itemsize"] = itemsize
        report["callback_output_dtype"] = str(value.dtype)
        report["callback_visible_output_bytes"] = elements * itemsize
        report["raw_integer_output_observed"] = itemsize == 1
        report["raw_integer_callback_observed"] = itemsize == 1 and settings.get("binding_mode", "wrapped") == "wrapped"
        if settings.get("sample_output"):
            flat = value.reshape((elements,))
            scale, zero = settings["output"]["scale"], settings["output"]["zero_point"]
            indices = [i * (elements - 1) // 63 for i in range(64)]
            report["output_samples_int8"] = [int(flat[i]) if itemsize == 1 else
                max(-128, min(127, int(round(float(flat[i]) / scale + zero)))) for i in indices]
            report["sample_coverage"] = "64_sparse_synthetic_output_elements"

        report["output_delivery"] = "native_return" if settings.get("binding_mode") == "native_base" else "callback"
        if settings.get("conversion_probe") and itemsize == 1:
            # time the conversion independently using a small enlargement output only
            try:
                from ulab import numpy as np
                begin = time.ticks_ms()
                floating = np.array(value, dtype=np.float)
                report["float_copy_ms"] = time.ticks_diff(time.ticks_ms(), begin)
                begin = time.ticks_ms()
                floating -= settings["output"]["zero_point"]
                floating *= settings["output"]["scale"]
                report["dequantization_arithmetic_ms"] = time.ticks_diff(time.ticks_ms(), begin)
                del floating
            except Exception as error:
                report["conversion_probe_error_type"] = type(error).__name__
        report["stages"].append(memory("inside_output_callback"))
        return None

    binding = settings.get("binding_mode", "wrapped")
    report["binding_mode"] = binding
    native = None
    if binding == "native_base":
        # this is a guarded diagnostic of an internal interface, not a supported deployment API
        for base in getattr(ml.Model, "__bases__", ()):
            if hasattr(base, "predict"):
                native = base.predict
                break
        if native is None:
            raise NotImplementedError("Firmware does not expose a callable native base")
    report["binding_mode"] = binding
    report["pure_kernel_timing_measured"] = False
    fill = Fill()
    for repeat in range(settings["repeats"]):
        gc.collect()
        report["stage"] = "predicting"
        print("TINYSR_SPLIT_STAGE|predicting " + settings["component"] + " " + str(repeat + 1))
        started = time.ticks_ms()
        if native is None:
            model.predict([fill], callback=inspect_output)
        else:
            values = native(model, [fill])
            report["native_return_ms"] = time.ticks_diff(time.ticks_ms(), started)
            inspect_output(model, [fill], values)
            del values
        elapsed = time.ticks_diff(time.ticks_ms(), started)
        report["predict_with_input_fill_ms"].append(elapsed)
        report["input_fill_ms"].append(fill.elapsed)
        report["predict_excluding_input_fill_ms"].append(max(0, elapsed - fill.elapsed))
        report["output_ready_excluding_input_fill_ms"].append(max(0, report["call_to_output_ms"] - fill.elapsed))
        report["stages"].append(memory("after_prediction"))
        print("TINYSR_SPLIT_STAGE|prediction_ms " + str(elapsed))
        # publish each successful call before another prediction can lose the program state
        report["successful_predictions"] = len(report["input_fill_ms"])
        report["status"], report["stage"] = "running", "after_prediction"
        if not settings.get("compact_report"):
            print("TINYSR_SPLIT_PARTIAL|" + ujson.dumps(report))
    report["status"], report["stage"] = "complete", "finished"
except Exception as error:
    report["status"] = "failed"
    report["error_type"] = type(error).__name__
    report["stages"].append(memory("after_failure"))
    print("TINYSR_SPLIT_ERROR|" + repr(error))
    sys.print_exception(error)
finally:
    model = None
    gc.collect()
if settings.get("compact_report"):
    # restore one small final report without sample lists or duplicate partial reports
    report["heap_free_after_cleanup_bytes"] = gc.mem_free()
    keys = ("run_id", "component", "status", "stage", "weights_verified", "error_type",
            "load_ms", "model_bytes", "reported_tensor_arena_bytes",
            "heap_free_after_load_bytes", "heap_free_after_cleanup_bytes",
            "predict_with_input_fill_ms", "input_fill_ms", "predict_excluding_input_fill_ms",
            "callback_output_itemsize", "callback_output_dtype", "raw_integer_callback_observed",
            "successful_predictions", "full_pipeline_measured", "image_quality_measured")
    report = {key: report[key] for key in keys if key in report}
print("TINYSR_SPLIT_REPORT|" + ujson.dumps(report))
