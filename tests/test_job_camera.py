"""Exercise real SDK event parsing and the absence of requests during calculation"""

import json
import struct
from types import SimpleNamespace

import pytest
from tinysr.camera.job_camera import JobCamera, sdk_class
from tinysr.device.openmv.job_observer import TERMINAL_EVENT


class Serial:
    def __init__(self):
        self.is_open = True
        self.incoming = bytearray()
        self.writes = []

    @property
    def in_waiting(self):
        return len(self.incoming)

    def read(self, size):
        value = bytes(self.incoming[:size])
        del self.incoming[:size]
        return value

    def write(self, value):
        self.writes.append(bytes(value))
        return len(value)


def transport(serial, callback):
    from openmv.transport import Transport

    return Transport(serial, crc=True, seq=True, max_payload=4096,
                     timeout=0.01, event_callback=callback)


def event_bytes(channel, event):
    from openmv.constants import Flags, Opcode

    serial = Serial()
    sender = transport(serial, lambda *_: None)
    sender.send_packet(Opcode.CHANNEL_EVENT, channel, Flags.EVENT, struct.pack("<H", event))
    return b"".join(serial.writes)


def test_real_sdk_passive_event_parser_sends_nothing_without_ack_requests():
    serial = Serial()
    received = []
    receiver = transport(serial, lambda *value: received.append(value))
    for part in (event_bytes(4, 5), event_bytes(4, TERMINAL_EVENT)):
        # split USB input to exercise partial frames and CRC parsing
        serial.incoming.extend(part[:7])
        receiver.recv_packet(poll_events=True)
        serial.incoming.extend(part[7:])
        receiver.recv_packet(poll_events=True)
    assert received == [(4, 5), (4, TERMINAL_EVENT)]
    assert serial.writes == []
    assert receiver.stats["sent"] == 0


def test_real_sdk_timeout_after_start_never_resyncs_or_exits(monkeypatch):
    from openmv.constants import Opcode
    from openmv.exceptions import TimeoutException

    sdk = object.__new__(sdk_class())
    sdk._serial = Serial()
    calls = []

    def fail_receive():
        raise TimeoutException("original timeout")

    sdk.transport = SimpleNamespace(send_packet=lambda *args: calls.append(args),
                                    recv_packet=fail_receive)
    sdk._resync = lambda: pytest.fail("a running job must not be resynchronized")
    monkeypatch.setattr("sys.exit", lambda *_: pytest.fail("the SDK must not exit silently"))
    with pytest.raises(TimeoutException, match="original timeout"):
        sdk._send_cmd_wait_resp(Opcode.CHANNEL_WRITE, 4, b"start packet")
    assert calls == [(Opcode.CHANNEL_WRITE, 4, 0, b"start packet")]


def test_real_sdk_setup_io_error_cannot_be_converted_to_a_successful_process_exit(monkeypatch):
    from openmv.constants import Opcode

    sdk = object.__new__(sdk_class())
    sdk._serial = Serial()
    def fail_write(*_):
        raise OSError("port disconnected")
    sdk.transport = SimpleNamespace(send_packet=fail_write)
    monkeypatch.setattr("sys.exit", lambda *_: pytest.fail("do not hide setup failures with exit zero"))
    with pytest.raises(OSError, match="disconnected"):
        sdk._send_cmd_wait_resp(Opcode.PROTO_VERSION)


def test_real_sdk_query_guard_blocks_before_any_packet_is_sent():
    sdk = object.__new__(sdk_class())
    sdk.calculation_active = True
    sdk.blocked_queries = 0
    sdk.get_channel = lambda **_: 4
    with pytest.raises(RuntimeError, match="forbidden"):
        sdk.read_stdout()
    assert sdk.blocked_queries == 1


class SDK:
    def __init__(self, port, **options):
        assert options["ack"] is False
        self.caps = {"ack": False, "crc": True, "seq": True}
        self.calls = []
        self.blocked_queries = 0
        self.transport = SimpleNamespace(event_callback=lambda *_: None, stats={"sent": 0})
        self.ready = {"run_id": "a" * 16, "status": "ready"}
        self.result = {"run_id": "a" * 16, "report": {"run_id": "a" * 16,
                       "status": "complete", "stage": "feature_check"}}
        self.started = False

    def connect(self):
        self.calls.append("connect")

    def disconnect(self):
        self.calls.append("close")

    def stop(self, **_):
        self.calls.append("stop")

    def version(self):
        return {"firmware_version": (5, 0, 1)}

    def streaming(self, enabled):
        self.calls.append(("stream", enabled))

    def exec(self, source, **_):
        self.calls.append("prepare")

    def update_channels(self):
        self.calls.append("channels")

    def has_channel(self, name):
        return True

    def get_channel(self, **_):
        return 4

    def channel_size(self, name):
        assert not self.calculation_active if hasattr(self, "calculation_active") else True
        return len(json.dumps(self.result if self.started else self.ready))

    def channel_read(self, name, size):
        return json.dumps(self.result if self.started else self.ready).encode()

    def channel_write(self, name, value):
        assert value == b"start"
        self.started = True

    def poll_events(self):
        self.calls.append("receive")
        self.transport.event_callback(4, 5)
        self.transport.event_callback(4, TERMINAL_EVENT)


def test_prepared_identity_is_checked_then_only_events_are_received():
    camera = JobCamera("fixture", factory=SDK)
    camera.prepare("device source", "srjob", "a" * 16)
    progress = []
    result = camera.execute(progress=progress.append)
    assert result["status"] == "complete"
    assert progress == ["input filled"]
    assert camera.completed and camera.outbound_packets_while_waiting == 0
    camera.close()
    assert camera.sdk.calls.count("stop") == 1
    assert camera.sdk.calls[-2:] == ["receive", "close"]


def test_wrong_prepared_identity_prevents_start():
    camera = JobCamera("fixture", factory=SDK)
    with pytest.raises(ValueError, match="identity"):
        camera.prepare("device source", "srjob", "b" * 16)
    assert not camera.sdk.started


def test_connection_loss_while_receiving_never_sends_stop():
    class Lost(SDK):
        def poll_events(self):
            raise OSError("USB lost")

    camera = JobCamera("fixture", factory=Lost)
    camera.prepare("device source", "srjob", "a" * 16)
    with pytest.raises(OSError, match="USB lost"):
        camera.execute()
    camera.close()
    assert camera.sdk.calls.count("stop") == 1
    assert camera.start_attempted and not camera.completed


def test_live_job_timeout_is_not_a_camera_failure_or_a_stop_request():
    class Busy(SDK):
        def poll_events(self):
            pass

    ticks = [0.0]
    camera = JobCamera("fixture", factory=Busy, clock=lambda: ticks[0],
                       pause=lambda seconds: ticks.__setitem__(0, ticks[0] + seconds))
    camera.prepare("device source", "srjob", "a" * 16)
    with pytest.raises(TimeoutError, match="stop command"):
        camera.execute(timeout=0.05)
    camera.close()
    assert camera.sdk.calls.count("stop") == 1
