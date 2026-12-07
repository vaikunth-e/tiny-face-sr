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

    class Fill:
        def __call__(self, destination, shape, dtype):
            begin = time.ticks_ms()
            for index in range(len(destination)):
                destination[index] = (index * 13 + 37) % 256
            self.elapsed = time.ticks_diff(time.ticks_ms(), begin)

    def inspect_output(current, inputs, outputs):
        value = outputs[0]
        # observe the firmware's real callback representation without copying its array
        itemsize = int(value.itemsize)
        elements = 1
        for dimension in settings["output"]["shape"]:
            elements *= dimension
        report["callback_output_itemsize"] = itemsize
        report["callback_output_dtype"] = str(value.dtype)
        report["callback_visible_output_bytes"] = elements * itemsize
        report["raw_integer_callback_observed"] = itemsize == 1
        report["stages"].append(memory("inside_output_callback"))
        return None

    fill = Fill()
    for repeat in range(settings["repeats"]):
        gc.collect()
        report["stage"] = "predicting"
        print("TINYSR_SPLIT_STAGE|predicting " + settings["component"] + " " + str(repeat + 1))
        started = time.ticks_ms()
        model.predict([fill], callback=inspect_output)
        elapsed = time.ticks_diff(time.ticks_ms(), started)
        report["predict_with_input_fill_ms"].append(elapsed)
        report["input_fill_ms"].append(fill.elapsed)
        report["stages"].append(memory("after_prediction"))
        print("TINYSR_SPLIT_STAGE|prediction_ms " + str(elapsed))
    report["predict_excluding_input_fill_ms"] = [
        max(0, report["predict_with_input_fill_ms"][i] - report["input_fill_ms"][i])
        for i in range(len(report["input_fill_ms"]))]
    report["status"], report["stage"] = "complete", "finished"
except Exception as error:
    report["error_type"] = type(error).__name__
    report["stages"].append(memory("after_failure"))
    print("TINYSR_SPLIT_ERROR|" + repr(error))
    sys.print_exception(error)
finally:
    model = None
    gc.collect()
print("TINYSR_SPLIT_REPORT|" + ujson.dumps(report))
