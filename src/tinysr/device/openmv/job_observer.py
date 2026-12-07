"""Observe the shared device calculation without host polling during inference"""

import gc
import json
import os
import time

PHASES = (
    "ready", "load_features", "features_loaded", "fill_input", "input_filled",
    "inference_returned", "copy_features", "features_copied", "features_unloaded",
    "allocate_output", "load_enlargement", "enlargement", "transfer", "finished",
)
TERMINAL_EVENT = 200
MAX_JOURNAL_BYTES = 65536


class JobObserver:
    """Keep a small durable record and expose completed metrics on one SDK channel"""

    def __init__(self, settings, root):
        import protocol

        self.started = False
        self.finished = False
        self.created = time.ticks_ms()
        self.run_id = settings["run_id"]
        self.payload = json.dumps({"run_id": self.run_id, "status": "ready"}).encode()
        self.path = root + "/benchmarks/job-" + self.run_id + ".jsonl"
        self.leds = None
        self.event_errors = 0
        self.journal_bytes = 0
        # the pinned mimxrt LED constructor accepts integer ids, not names
        try:
            from machine import LED

            self.leds = (LED(1), LED(2), LED(3))
            self.color(2)
        except (ImportError, AttributeError, ValueError, TypeError, OSError):
            self.leds = None
        # refuse a stale record rather than replacing a previous camera attempt
        try:
            os.stat(self.path)
        except OSError as error:
            if error.args[0] != 2:
                raise
        else:
            raise OSError("Job record already exists")
        with open(self.path, "w") as stream:
            stream.write("")
        self.channel = protocol.register(name=settings["job_channel"], backend=self)
        self.record("ready")

    def color(self, active):
        if self.leds is not None:
            for index, led in enumerate(self.leds):
                led.on() if index == active else led.off()

    def size(self):
        return len(self.payload)

    def read(self, offset, size):
        return memoryview(self.payload)[offset:offset + size]

    def poll(self):
        return self.finished

    def write(self, offset, data):
        # one exact start command is accepted while the device is still idle
        if offset != 0 or bytes(data) != b"start" or self.started or self.finished:
            raise ValueError("Invalid or repeated job start")
        self.started = True
        return len(data)

    def append(self, entry):
        line = json.dumps(entry) + "\n"
        if self.journal_bytes + len(line) > MAX_JOURNAL_BYTES:
            raise ValueError("Job journal exceeds its limit")
        with open(self.path, "a") as stream:
            stream.write(line)
        sync = getattr(os, "sync", None)
        if sync is not None:
            sync()
        self.journal_bytes += len(line)

    def event(self, number):
        try:
            self.channel.send_event(number, wait_ack=False)
        except (OSError, RuntimeError):
            # lost USB events must not cancel a calculation whose record is durable
            self.event_errors += 1

    def record(self, stage, *, tile=None):
        if stage not in PHASES:
            raise ValueError("Unknown job stage")
        entry = {"run_id": self.run_id, "stage": stage,
                 "elapsed_ms": time.ticks_diff(time.ticks_ms(), self.created),
                 "heap_free": gc.mem_free(), "heap_allocated": gc.mem_alloc()}
        if tile is not None:
            entry["tile"] = tile
        self.append(entry)
        self.event(PHASES.index(stage) + 1)

    def wait_start(self):
        # the host verifies this channel before sending the sole start command
        while not self.started:
            if time.ticks_diff(time.ticks_ms(), self.created) > 60000:
                raise RuntimeError("The host did not start the prepared job")
            time.sleep_ms(20)
        # yield once so the start response can leave USB before native computation
        time.sleep_ms(100)

    def finish(self, result):
        result["event_delivery_errors"] = self.event_errors
        result["led_indicator_available"] = self.leds is not None
        # publish completion only after cleanup and the final record are durable
        try:
            self.append({"run_id": self.run_id, "report": result})
        except (OSError, ValueError) as error:
            result["status"] = "failed"
            result["journal_error_type"] = type(error).__name__
        self.payload = json.dumps({"run_id": self.run_id, "report": result}).encode()
        self.finished = True
        self.color(1 if result["status"] == "complete" else 0)
        self.event(TERMINAL_EVENT)

    def idle(self):
        # repeat the terminal event so a lost notification need not lose the outcome
        self.event(TERMINAL_EVENT)
        time.sleep_ms(1000)
