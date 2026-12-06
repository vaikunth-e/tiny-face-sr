"""Temporary OpenMV 4.5.9 benchmark with synthetic INT8 inputs and no file writes"""

import gc
import os
import time
import ujson
import ml
import uhashlib
import ubinascii


def memory():
    # these counters describe the Python heap, not all external RAM
    return {
        "python_heap_free_bytes": gc.mem_free(),
        "python_heap_allocated_bytes": gc.mem_alloc(),
    }


report = {
    "schema": "tinysr.camera_deployment.v1",
    "status": "failed",
    "run_id": __RUN_ID__,
    "execution": "physical_camera_synthetic_inputs",
    "stages": [],
    "total_peak_ram_bytes": None,
    "image_quality_measured": False,
}

try:
    gc.collect()
    snapshot = memory()
    snapshot["stage"] = "before_load"
    report["stages"].append(snapshot)
    fs = os.statvfs("/")
    report["filesystem_total_bytes"] = int(fs[0] * fs[2])
    report["filesystem_free_bytes"] = int(fs[0] * fs[4])
    digest = uhashlib.sha256()
    with open(__MODEL_PATH__, "rb") as stream:
        while True:
            chunk = stream.read(4096)
            if not chunk:
                break
            digest.update(chunk)
    report["expected_weights_match"] = (
        ubinascii.hexlify(digest.digest()).decode() == __EXPECTED_HASH__
    )
    if not report["expected_weights_match"]:
        raise ValueError("Installed model differs from the selected local artifact")
    print("TINYSR_DEPLOY_STAGE|loading")
    begin = time.ticks_ms()
    model = ml.Model(__MODEL_PATH__, load_to_fb=True)
    report["load_ms"] = time.ticks_diff(time.ticks_ms(), begin)
    report["model_bytes"] = int(model.len)
    report["reported_tensor_arena_bytes"] = int(model.ram)
    report["input_shapes"] = [list(x) for x in model.input_shape]
    report["output_shapes"] = [list(x) for x in model.output_shape]
    output_values = 0
    for shape in model.output_shape:
        size = 1
        for dimension in shape:
            size *= dimension
        output_values += size
    report["firmware_float_output_copy_bytes_derived"] = 4 * output_values
    snapshot = memory()
    snapshot["stage"] = "after_load"
    report["stages"].append(snapshot)
    if len(model.input_shape) != 1 or model.input_dtype[0] not in ("b", "B"):
        raise ValueError("This benchmark accepts one 8-bit integer input")

    class Fill:
        def __call__(self, destination, shape, dtype):
            begin = time.ticks_ms()
            # record the Python fill cost so it is not mistaken for convolution time
            for index in range(len(destination)):
                destination[index] = index % 256
            self.fill_ms = time.ticks_diff(time.ticks_ms(), begin)

    def discard_outputs(model, inputs, outputs):
        # firmware 4.5.9 has already created float outputs before this callback
        return None

    print("TINYSR_DEPLOY_STAGE|warmup")
    fill = Fill()
    model.predict([fill], callback=discard_outputs)
    times = []
    fills = []
    for index in range(3):
        gc.collect()
        begin = time.ticks_ms()
        model.predict([fill], callback=discard_outputs)
        times.append(time.ticks_diff(time.ticks_ms(), begin))
        fills.append(fill.fill_ms)
        print("TINYSR_DEPLOY_STAGE|repeat_" + str(index + 1))
    report["predict_with_input_fill_ms"] = times
    report["input_fill_ms"] = fills
    report["timing_includes_firmware_float_output_conversion"] = True
    report["timing_excludes_between_repeat_gc"] = True
    report["predict_excluding_fill_ms"] = [max(0, a - b) for a, b in zip(times, fills)]
    snapshot = memory()
    snapshot["stage"] = "after_predictions"
    report["stages"].append(snapshot)
    report["status"] = "complete"
except Exception as error:
    # retain detailed errors only in the private console, not the anonymous report
    print("TINYSR_DEPLOY_ERROR|" + repr(error))
    report["failed"] = True
finally:
    model = None
    gc.collect()

print("TINYSR_DEPLOY_REPORT|" + ujson.dumps(report))
