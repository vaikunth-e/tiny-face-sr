# run the accepted split model without writing photographs or results to flash
import gc
import time
import json
import hashlib
import binascii
import os
import sys
import ml
import image
import micropython

settings = __SETTINGS__
report = {"run_id": settings["run_id"], "status": "failed", "stage": "start",
          "full_pipeline_measured": False, "image_quality_measured": False,
          "memory_stages": []}
model = None
cache = None
source = full = None
job = None
input_started = input_finished = 0
owned_digest = None


class LoadCheckDone(Exception):
    pass


class FeatureCheckDone(Exception):
    pass


def phase(stage):
    report["stage"] = stage
    if job is not None:
        job.record(stage)


def notice(message):
    # the quiet session receives camera events instead of querying console text
    if not settings.get("job_channel"):
        print("TINYSR_SPLIT_STAGE|" + message)


def heap_layout(label):
    # use the same instrumentation during the load check and full viewer execution
    if not settings.get("job_channel"):
        print("TINYSR_HEAP_BEGIN|" + label)
        micropython.mem_info()
        print("TINYSR_HEAP_END|" + label)


def memory(stage):
    # heap counters include GC-owned model memory; do not add the arena a second time
    report["memory_stages"].append({"stage": stage,
        "python_heap_free_bytes": gc.mem_free(),
        "python_heap_allocated_bytes": gc.mem_alloc()})


def app_root():
    # match the resident app's mount order rather than assuming flash is at /
    for parent in ("/sdcard", "/sd", "/flash", ""):
        candidate = parent + "/TinyFaceSR"
        try:
            os.stat(candidate + "/config.json")
        except OSError:
            continue
        return candidate
    raise OSError("TinyFaceSR/config.json was not found on a mounted camera drive")


def verify(entry):
    # release checksum buffers and file objects before the loader asks for its arena
    digest = hashlib.sha256()
    with open(entry["path"], "rb") as stream:
        if settings.get("model_storage") == "rom":
            # the model loader uses this same file-buffer interface to avoid a RAM copy
            mapped = memoryview(stream)
            if len(mapped) != entry["bytes"]:
                raise ValueError("ROM model mapping has an unexpected size")
            mapped = None
            report[entry["component"] + "_rom_mapped"] = True
        while True:
            chunk = stream.read(4096)
            if not chunk:
                break
            digest.update(chunk)
    if binascii.hexlify(digest.digest()).decode() != entry["sha256"]:
        raise ValueError("Installed model checksum differs")


def load(name):
    entry = settings["components"][name]
    verify(entry)
    gc.collect()
    memory("before_" + name + "_load")
    heap_layout("before_" + name)
    try:
        current = ml.Model(entry["path"])
    except Exception:
        heap_layout("failed_" + name)
        raise
    heap_layout("loaded_" + name)
    report[name + "_model_bytes"] = int(current.len)
    report[name + "_arena_bytes"] = int(current.ram)
    memory("after_" + name + "_load")
    for key in ("input", "output"):
        expected = entry[key]
        if (list(getattr(current, key + "_shape")[0]) != expected["shape"]
                or getattr(current, key + "_dtype")[0] != "b"
                or getattr(current, key + "_zero_point")[0] != expected["zero_point"]
                or abs(getattr(current, key + "_scale")[0] - expected["scale"]) > 0.0000001):
            raise ValueError("Component tensor metadata differs")
    return current


def retain(current, inputs, outputs):
    global cache, owned_digest
    report["input_ready_to_callback_ms"] = time.ticks_diff(time.ticks_ms(), input_finished)
    report["inference_completed"] = True
    if job is not None:
        phase("inference_returned")
    value = outputs[0]
    if value.itemsize != 1 or str(value.dtype) not in ("98", "b", "int8"):
        raise ValueError("Raw INT8 output is required")
    report["stage"] = "retain_features"
    gc.collect()
    memory("before_feature_copy")
    if job is not None:
        phase("copy_features")
    begin = time.ticks_ms()
    # allocate the owned copy only when features exist, after arena planning has finished
    cache = bytearray(memoryview(value))
    if len(cache) != 128 * 128 * 64:
        raise ValueError("Unexpected feature byte count")
    report["feature_copy_ms"] = time.ticks_diff(time.ticks_ms(), begin)
    if job is not None:
        # retain only the comparison result, never an image-derived digest in reports
        owned_digest = hashlib.sha256(cache).digest()
        phase("features_copied")
    memory("after_feature_copy")


def fill_rgb(destination, shape, dtype):
    global input_started, input_finished
    input_started = time.ticks_ms()
    if job is not None:
        phase("fill_input")
    if source is None:
        for i in range(len(destination)):
            destination[i] = (i * 13 + 37) % 256
    else:
        scale = settings["components"]["features"]["input"]["scale"]
        zero = settings["components"]["features"]["input"]["zero_point"]
        for y in range(128):
            for x in range(128):
                # firmware 5.0.1 parses coordinates as one two-element sequence
                rgb = source.get_pixel((x, y), rgbtuple=True)
                for c in range(3):
                    value = max(-128, min(127, int(round(rgb[c] / 255.0 / scale + zero))))
                    destination[(y * 128 + x) * 3 + c] = value & 255
    input_finished = time.ticks_ms()
    report["input_fill_ms"] = time.ticks_diff(input_finished, input_started)
    if job is not None:
        phase("input_filled")


def fill_tile(destination, shape, dtype):
    view = memoryview(cache)
    for y in range(20):
        begin = ((top + y) * 128 + left) * 64
        destination[y * 1280:(y + 1) * 1280] = view[begin:begin + 1280]


def compose(current, inputs, outputs):
    value = outputs[0]
    if value.itemsize != 1 or str(value.dtype) not in ("98", "b", "int8"):
        raise ValueError("Enlargement did not return signed INT8")
    if settings["check"]:
        return None
    flat = value.reshape((160 * 160 * 3,))
    scale = settings["components"]["enlargement"]["output"]["scale"]
    zero = settings["components"]["enlargement"]["output"]["zero_point"]
    for y in range(y0 * 8, y1 * 8):
        for x in range(x0 * 8, x1 * 8):
            offset = ((y - top * 8) * 160 + x - left * 8) * 3
            background = full.get_pixel((x, y), rgbtuple=True)
            rgb = tuple(max(0, min(255, int(round(background[c] +
                        (int(flat[offset + c]) - zero) * scale * 255)))) for c in range(3))
            full.set_pixel((x, y), rgb)
    return None


try:
    report["stage"] = "locate_app"
    root = app_root()
    if settings.get("job_channel"):
        job = JobObserver(settings, root)
        job.wait_start()
    try:
        import vfs
        # query operations are read-only; retain the actual API error if it differs
        count = vfs.rom_ioctl(1)
        report["rom_count_return_type"] = type(count).__name__
        report["rom_partition_bytes"] = [len(vfs.rom_ioctl(2, i)) for i in range(count)]
    except Exception as rom_error:
        report["rom_query_error_type"] = type(rom_error).__name__
        report["rom_query_error"] = str(rom_error)
    # keep writable app data on its mount while loading weights from the chosen store
    storage = settings.get("model_storage", "filesystem")
    if storage not in ("filesystem", "rom"):
        raise ValueError("Unknown model storage")
    report["model_storage"] = storage
    for name, entry in settings["components"].items():
        entry["component"] = name
        parent = "/rom" if storage == "rom" else root + "/benchmarks"
        entry["path"] = parent + "/" + entry["path"].rsplit("/", 1)[1]
    if not settings["check"]:
        if settings["photo"]:
            report["stage"] = "load_photo"
            notice("opening saved camera photo")
            photo = root + "/photos/" + settings["photo"].rsplit("/", 1)[1]
            frame = image.Image(photo)
            if frame.format() != image.RGB565:
                report["stage"] = "convert_photo"
                frame = frame.to_rgb565()
        else:
            report["stage"] = "capture"
            import sensor
            sensor.reset()
            sensor.set_pixformat(sensor.RGB565)
            sensor.set_framesize(sensor.QVGA)
            sensor.skip_frames(time=1000)
            frame = sensor.snapshot()
        report["stage"] = "crop_photo"
        x, y, side = settings["roi"]
        if min(x, y) < 0 or side < 1 or x + side > frame.width() or y + side > frame.height():
            raise ValueError("Square crop is outside the photograph")
        source = frame.copy(roi=(x, y, side, side), x_scale=128 / side,
                            y_scale=128 / side, hint=image.BICUBIC)
        frame = None
        gc.collect()
    phase("load_features")
    notice("loading INT8 feature model")
    model = load("features")
    if job is not None:
        phase("features_loaded")
    if settings["load_only"]:
        raise LoadCheckDone
    report["stage"] = "predict_features"
    notice("extracting INT8 features")
    begin = time.ticks_ms()
    model.predict([fill_rgb], callback=retain)
    report["feature_ms"] = time.ticks_diff(time.ticks_ms(), begin)
    model = None
    gc.collect()
    report["retained_feature_bytes"] = len(cache)
    report["heap_after_feature_unload"] = gc.mem_free()
    memory("after_feature_unload")
    if job is not None:
        report["feature_copy_survived_unload"] = hashlib.sha256(cache).digest() == owned_digest
        if not report["feature_copy_survived_unload"]:
            raise ValueError("Owned features changed after releasing their interpreter")
        owned_digest = None
        phase("features_unloaded")
    if settings.get("feature_only"):
        raise FeatureCheckDone
    # allocate the final image after releasing the larger feature interpreter
    phase("allocate_output")
    full = image.Image(1024, 1024, image.RGB565, copy_to_fb=True)
    if source is not None:
        full.draw_image(source, 0, 0, x_scale=8, y_scale=8, hint=image.BICUBIC)
    source = None
    gc.collect()
    phase("load_enlargement")
    model = load("enlargement")
    report["heap_with_cache_and_enlargement"] = gc.mem_free()
    begin = time.ticks_ms()
    tasks = settings["tiles"][:1] if settings["check"] else settings["tiles"]
    phase("enlargement")
    for number, tile in enumerate(tasks):
        y0, y1, top, x0, x1, left = tile
        model.predict([fill_tile], callback=compose)
        if job is not None and (number == 0 or (number + 1) % 8 == 0):
            job.record("enlargement", tile=number + 1)
        notice("tile " + str(number + 1) + "/" + str(len(tasks)))
    report["enlargement_and_composition_ms"] = time.ticks_diff(time.ticks_ms(), begin)
    report["tiles_completed"] = len(tasks)
    model = cache = None
    gc.collect()
    if not settings["check"]:
        phase("transfer")
        full.flush()
    report["status"] = "complete"
except LoadCheckDone:
    report["status"] = "complete"
    report["stage"] = "feature_load_only"
except FeatureCheckDone:
    report["status"] = "complete"
    report["stage"] = "feature_check"
except Exception as error:
    report["error_type"] = type(error).__name__
    if error.args and type(error.args[0]) is int:
        report["error_errno"] = error.args[0]
    print("TINYSR_SPLIT_ERROR|" + str(error))
    if hasattr(sys, "print_exception"):
        # keep the detailed traceback local while the exported report stays image-free
        sys.print_exception(error)
finally:
    model = cache = None
    gc.collect()
    memory("after_cleanup")
if job is not None:
    job.finish(report)
else:
    print("TINYSR_SPLIT_REPORT|" + json.dumps(report))
# retain the framebuffer until the host has downloaded it and stops this script
while True:
    if job is not None:
        job.idle()
    else:
        time.sleep_ms(100)
