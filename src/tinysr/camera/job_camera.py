"""Use the pinned SDK to wait for camera jobs without active console queries"""

import json
from importlib.metadata import version
from time import monotonic, sleep

from tinysr.device.openmv.job_observer import MAX_JOURNAL_BYTES, PHASES, TERMINAL_EVENT


def sdk_class():
    """Keep SDK negotiation and framing without automatic command recovery"""
    if version("openmv") != "1.0.9":
        raise RuntimeError("This execution check requires openmv==1.0.9")
    from openmv import Camera

    class QuietSDK(Camera):
        calculation_active = False
        blocked_queries = 0

        def _send_cmd_wait_resp(self, opcode, channel=0, data=b""):
            if self.calculation_active:
                self.blocked_queries += 1
                raise RuntimeError("Active requests are forbidden while the camera calculates")
            # use the same framing once, without SDK resync or process-exit handlers
            if not self.is_connected():
                raise ConnectionError("The camera job connection is closed")
            from openmv.constants import Opcode

            if opcode in (Opcode.SYS_RESET, Opcode.SYS_BOOT):
                raise RuntimeError("Reset commands are not part of this execution check")
            self.transport.send_packet(opcode, channel, 0, data)
            return self.transport.recv_packet()

    return QuietSDK


class JobCamera:
    """Own one negotiated connection and never stop an unconfirmed running job"""

    def __init__(self, port, *, factory=None, clock=monotonic, pause=sleep):
        self.sdk = (factory or sdk_class())(port, timeout=5, max_retry=1, ack=False)
        self.clock, self.pause = clock, pause
        self.start_attempted = False
        self.completed = False
        self.events = []
        self.rebooted = False
        self.outbound_packets_while_waiting = None
        self.sdk.connect()

    def close(self):
        # close USB without sending SDK stop or reset commands, including after Ctrl+C
        self.sdk.disconnect()

    def prepare(self, script, channel, run_id, *, timeout=20):
        if self.start_attempted:
            raise RuntimeError("Use a fresh connection for each prepared camera job")
        self.sdk.stop(timeout=30)
        firmware = tuple(self.sdk.version()["firmware_version"])
        if firmware != (5, 0, 1):
            raise RuntimeError("This check is pinned to the observed firmware 5.0.1")
        if self.sdk.caps["ack"]:
            raise RuntimeError("Quiet execution requires ACK negotiation to be disabled")
        if not self.sdk.caps["crc"] or not self.sdk.caps["seq"]:
            raise RuntimeError("Quiet execution requires CRC and sequence validation")
        self.sdk.streaming(True)
        self.sdk.exec(script, timeout=30)
        deadline = self.clock() + timeout
        while self.clock() < deadline:
            self.sdk.update_channels()
            if self.sdk.has_channel(channel):
                size = self.sdk.channel_size(channel)
                if not 0 < size <= 512:
                    raise ValueError("Invalid prepared-job record size")
                ready = json.loads(self.sdk.channel_read(channel, size))
                if ready != {"run_id": run_id, "status": "ready"}:
                    raise ValueError("Prepared job identity differs")
                self.channel, self.run_id = channel, run_id
                self.channel_id = self.sdk.get_channel(name=channel)
                self.previous_callback = self.sdk.transport.event_callback
                self.sdk.transport.event_callback = self._event
                return firmware
            self.pause(0.05)
        raise TimeoutError("The idle camera did not prepare its job channel")

    def _event(self, channel, event):
        if channel == self.channel_id:
            if 1 <= event <= len(PHASES) or event == TERMINAL_EVENT:
                self.events.append((self.clock(), event))
                if event == TERMINAL_EVENT:
                    self.completed = True
                    self.sdk.calculation_active = False
        else:
            if channel == 0:
                from openmv.constants import EventType

                self.rebooted = self.rebooted or event == EventType.SOFT_REBOOT
            self.previous_callback(channel, event)

    def execute(self, *, timeout=7200, progress=print):
        if self.start_attempted:
            raise RuntimeError("A camera job cannot be started twice")
        self.start_attempted = True
        started = self.clock()
        # the channel is already checked and idle before this sole start request
        self.sdk.channel_write(self.channel, b"start")
        self.sdk.calculation_active = not self.completed
        packets_before = self.sdk.transport.stats["sent"]
        last_notice, consumed = started, 0
        while not self.completed:
            if self.rebooted:
                raise ConnectionError("Camera rebooted during the job; collect its stage record")
            if self.clock() - started >= timeout:
                raise TimeoutError("Observation ended; no stop command was sent")
            # the pinned SDK only receives events here; no channel or stdout query
            self.sdk.poll_events()
            for _, event in self.events[consumed:]:
                if event != TERMINAL_EVENT:
                    progress(PHASES[event - 1].replace("_", " "))
            consumed = len(self.events)
            if self.clock() - last_notice >= 15:
                progress(f"Waiting quietly; elapsed {int(self.clock() - started)} seconds")
                last_notice = self.clock()
            self.pause(0.02)
        self.outbound_packets_while_waiting = self.sdk.transport.stats["sent"] - packets_before
        # the completed device program is now idle and serves its retained report
        size = self.sdk.channel_size(self.channel)
        if not 0 < size <= MAX_JOURNAL_BYTES:
            raise ValueError("Invalid completed-job record size")
        value = json.loads(self.sdk.channel_read(self.channel, size))
        if value.get("run_id") != self.run_id or not isinstance(value.get("report"), dict):
            raise ValueError("Completed job identity differs")
        result = value["report"]
        if result.get("run_id") != self.run_id or result.get("status") not in ("complete", "failed"):
            raise ValueError("Invalid camera job outcome")
        return result

    def get_image(self):
        if not self.completed:
            raise RuntimeError("An unfinished camera job cannot transfer an image")
        from tinysr.camera.protocol_camera import ProtocolCamera

        return ProtocolCamera.get_image(self, expected=(1024, 1024), timeout=60)

    def console(self):
        if not self.completed:
            raise RuntimeError("Console requests are forbidden before job completion")
        parts = []
        for _ in range(64):
            value = self.sdk.read_stdout()
            if not value:
                break
            parts.append(value)
            if sum(map(len, parts)) >= 65536:
                break
        return "".join(parts)
