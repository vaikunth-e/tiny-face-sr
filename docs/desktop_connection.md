# Desktop viewer connection

Run `python -m tinysr camera view --backend desktop` with OpenMV IDE closed. Finish camera-owned jobs before switching modes.

`CameraStream` uses `ProtocolCamera` and the official OpenMV SDK to negotiate the connection, start QVGA preview and read decoded RGB frames. The viewer uses those pixels for display, detection and super-resolution; stills are saved as JPEGs. One worker owns the connection and closes it after a failed startup or disconnect.

The legacy USBDBG client is available through `CameraStream(port, legacy=True)` for older firmware. The modern client does not fall back automatically. The SDK path supports firmware 5.0.1, which uses the negotiated protocol rather than the legacy fixed-size requests.
