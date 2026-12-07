# Desktop viewer connection

The desktop viewer previously opened CameraStream through the legacy USBDBG client. Firmware 5.0.1 uses the negotiated channel protocol, so that path could time out while waiting for four console-length bytes even though the official client could connect. The camera-side GAN adapter had already been updated; desktop acquisition had not.

CameraStream now uses the existing ProtocolCamera adapter and official openmv client by default. It stops the prior script, clears old console output, enables frame streaming, starts the same QVGA preview program and waits for its ready token. The same connection owner reads frames and closes the port. Failed startup also closes the connection. The legacy transport remains available explicitly through CameraStream(port, legacy=True) for older firmware integrations; there is no automatic fallback after a failed modern connection.

The official client returns decoded RGB pixels. Those pixels are retained directly for preview, face detection and desktop SR, without another JPEG conversion in that path. Saving a still creates a high-quality JPEG on the computer. Explicit legacy acquisition retains its original JPEG bytes. This does not change trained model files, ROM installation, camera application files or firmware.

Launch the desktop viewer with `python -m tinysr camera view --backend desktop`. Close the IDE and other camera applications first. Do not connect while a camera-owned GAN job is still running: allow that job to finish and recover its journal before resetting the camera. Once idle, reconnect the camera and open the desktop viewer.

Validation uses the actual ProtocolCamera adapter with a simulated SDK transport to exercise startup order, split readiness text, frame decoding, exact retained RGB pixels, still saving, repeated connection cleanup and failure cleanup. The existing explicit legacy checks are retained. This fixes a source-confirmed protocol mismatch; physical preview and connection stability still require testing on the camera.
