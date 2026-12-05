"""
mccli.py : CLI interface to MeschCore BLE companion app
"""

import asyncio
import logging
from typing import Optional


# Make bleak optional - only fail if BLE operations are attempted
try:
    from bleak import BleakClient, BleakScanner
    from bleak.backends.characteristic import BleakGATTCharacteristic
    from bleak.backends.device import BLEDevice
    from bleak.backends.scanner import AdvertisementData
    from bleak.exc import BleakDeviceNotFoundError
    BLEAK_AVAILABLE = True
except ImportError:
    BLEAK_AVAILABLE = False
    BleakClient = None
    BleakGATTCharacteristic = None

# Get logger
logger = logging.getLogger("meshcore")

UART_SERVICE_UUID = "6E400001-B5A3-F393-E0A9-E50E24DCCA9E"
UART_RX_CHAR_UUID = "6E400002-B5A3-F393-E0A9-E50E24DCCA9E"
UART_TX_CHAR_UUID = "6E400003-B5A3-F393-E0A9-E50E24DCCA9E"

class BLEConnection:
    # Upper bound on a single write (lock acquisition included). Healthy writes
    # measured 0.06-0.17s against real hardware; observed stalls ran 20s to
    # minutes, so this preempts them rather than waiting for CoreBluetooth.
    WRITE_TIMEOUT = 10.0
    # Upper bound on releasing a client whose link dropped (see
    # _release_dropped_client).
    DISCONNECT_TIMEOUT = 10.0
    # Bound notification and pairing setup before a waiting stop can proceed.
    SETUP_TIMEOUT = 30.0

    def __init__(self, address=None, device=None, client=None, pin=None):
        """
        Constructor: specify address or an existing BleakClient.

        Args:
            address (str, optional): The Bluetooth address of the device.
            device (BLEDevice, optional): A BLEDevice instance.
            client (BleakClient, optional): An existing BleakClient instance.
            pin (str, optional): PIN for BLE pairing authentication.
        """
        if not BLEAK_AVAILABLE:
          raise ImportError(
              f"BLE requires 'bleak' package to be installed."
          )

        self.address = address
        self._user_provided_address = address
        self.client = client
        self._user_provided_client = client
        self.device = device
        self._user_provided_device = device
        self.pin = pin
        self.rx_char = None
        self._disconnect_callback = None
        self._background_tasks: set[asyncio.Task] = set()
        self._write_lock_obj: Optional[asyncio.Lock] = None
        self._connect_lock_obj: Optional[asyncio.Lock] = None
        # True while connect() is working on self.client; a disconnect callback
        # for that client must not release its D-Bus connection yet (see
        # handle_disconnect).
        self._connecting = False
        # The client the in-flight connect() is working on. handle_disconnect
        # resets self.client when the current client drops, so the deferral
        # decision must not go through self.client; it compares against this
        # reference instead (set in _connect, cleared in connect()'s finally).
        self._connect_client: Optional[BleakClient] = None
        # A client whose link dropped during connect(); released once the
        # attempt has finished instead of under the running connect().
        self._deferred_release: Optional[BleakClient] = None
        # A live client being retired, including a release that exceeded its
        # settlement budget. No replacement may start until it has settled.
        self._live_release: Optional[tuple[BleakClient, asyncio.Task]] = None

    @property
    def _write_lock(self) -> asyncio.Lock:
        """Serialises write_gatt_char().

        Two overlapping writes to the same characteristic drop the link outright
        (observed on macOS/CoreBluetooth: "BLE write failed: 19", connection
        gone). Nothing above this layer guarantees callers are sequential --
        schedulers, health checks and user commands all issue independently --
        so the transport has to enforce it.

        Lazily created so it binds to the running loop, mirroring the
        _mesh_request_lock property in commands/base.py. Read through getattr so
        an instance built without __init__ still works.
        """
        lock = getattr(self, "_write_lock_obj", None)
        if lock is None:
            lock = asyncio.Lock()
            self._write_lock_obj = lock
        return lock

    @property
    def _connect_lock(self) -> asyncio.Lock:
        """One owner of connection-attempt state, including deferred teardown."""
        lock = getattr(self, "_connect_lock_obj", None)
        if lock is None:
            lock = asyncio.Lock()
            self._connect_lock_obj = lock
        return lock

    def _spawn_background(self, coro) -> asyncio.Task:
        """Create a tracked background task (prevents GC of fire-and-forget tasks)."""
        task = asyncio.create_task(coro)
        self._background_tasks.add(task)
        task.add_done_callback(self._background_tasks.discard)
        return task

    async def _cleanup_stale_client(self) -> bool:
        """Settle a live client before replacing it.

        connect() always overwrites self.client with a fresh BleakClient on
        reconnect. If the previous client's GATT notification subscription
        (start_notify on UART_TX_CHAR_UUID) is never torn down, the stale
        registration survives at the BlueZ D-Bus level and every future
        notification fires twice: once for the stale registration, once for
        the new one.
        """
        if self.client is not None and self.client.is_connected:
            retiring = self.client
            self.rx_char = None
            release = self._spawn_background(self._release_dropped_client(retiring))
            return await self._settle_live_release(retiring, release)
        return True

    async def _release_dropped_client(self, client) -> Optional[Exception]:
        """Release a dropped or retiring client, returning any native error.

        On Linux, bleak releases the D-Bus connection it opened for a link only
        in disconnect(), not when the link drops. BlueZ keeps the notify
        session that connection started and turns it back on at the next
        connect, so every later notification would arrive once more for each
        link that dropped before. With the link already down, disconnect()
        leaves the device alone and only lets go of the bus.

        Request cancellation at DISCONNECT_TIMEOUT. A backend that delays
        cancellation can outlive that timeout; live releases remain tracked
        separately until settlement.
        """
        try:
            await asyncio.wait_for(client.disconnect(), timeout=self.DISCONNECT_TIMEOUT)
        except Exception as exc:
            logger.debug("BLE client release failed", exc_info=True)
            return exc
        return None

    async def _settle_release(self, release: asyncio.Task) -> bool:
        """Observe a live release without cancelling it or losing caller cancellation.

        Wait at most twice DISCONNECT_TIMEOUT. The caller retains ownership
        of an unfinished release even after that deadline; no replacement
        can proceed until the task is terminal and its link is down.
        Return whether the waiting caller was cancelled.
        """
        loop = asyncio.get_running_loop()
        deadline = loop.time() + 2 * self.DISCONNECT_TIMEOUT
        cancelled = False
        while True:
            remaining = deadline - loop.time()
            if remaining <= 0:
                break
            try:
                # Observe completion without consuming the task's cancellation.
                # Unlike wait_for(shield(...)), this also preserves cancellation
                # of the waiter when completion races it on Python 3.10.
                await asyncio.wait({release}, timeout=remaining)
                break
            except asyncio.CancelledError:
                cancelled = True
                if release.done():
                    break
        if release.cancelled():
            logger.debug("BLE client release was cancelled")
        return cancelled

    async def _settle_live_release(self, client, release: asyncio.Task) -> bool:
        """Keep a failed or unfinished live release reachable for the next call."""
        self._live_release = (client, release)
        cancelled = await self._settle_release(release)
        if release.done() and not client.is_connected:
            self._live_release = None
        if cancelled:
            raise asyncio.CancelledError
        return self._live_release is None

    async def _finish_live_release(self) -> bool:
        if self._live_release is None:
            return True
        client, release = self._live_release
        if release.done() and client.is_connected:
            release = self._spawn_background(self._release_dropped_client(client))
        return await self._settle_live_release(client, release)

    async def connect(self):
        """
        Connects to the device.

        If a BleakClient was provided to the constructor, it uses that.
        Otherwise, it will scan or connect based on the provided address.

        Returns:
            The address used for connection, or None on failure.
        """
        result = None
        async with self._connect_lock:
            if not await self._finish_live_release():
                logger.debug("Previous BLE client release is still unsettled")
                return None
            self._connecting = True
            self.rx_char = None
            try:
                result = await self._connect()
            finally:
                try:
                    deferred = self._deferred_release
                    # Failed or cancelled setup may leave a link open without
                    # a drop callback. Retire that client after setup unwinds.
                    if deferred is None and result is None:
                        deferred = self._connect_client
                        if deferred is not None and self.client is deferred:
                            self._deferred_release = deferred
                    if deferred is not None:
                        # A failed setup may close without a native callback.
                        # Detach the attempt before releasing it, not in the
                        # callback, so the retired client cannot remain current.
                        if self.client is deferred:
                            self._reset_client()
                        # Bleak may have restored the physical link inside its
                        # retry. Settle that live link before another attempt
                        # can replace it. Already-down clients only need bus
                        # cleanup, which can remain asynchronous.
                        release = self._spawn_background(
                            self._release_dropped_client(deferred)
                        )
                        if deferred.is_connected:
                            # Preserve attempt ownership through the settle budget;
                            # an unfinished live release stays tracked.
                            await self._settle_live_release(deferred, release)
                finally:
                    self._deferred_release = None
                    self._connect_client = None
                    self._connecting = False
        return result

    async def _connect(self):
        logger.debug(f"Connecting with client: {self.client}, address: {self.address}, device: {self.device}")

        if not await self._cleanup_stale_client():
            logger.debug("Previous BLE client release is still unsettled")
            return None

        if self.client:
            logger.debug("Using pre-configured BleakClient.")
            assert isinstance(self.client, BleakClient)
            if self.client.is_connected:
                logger.error("Previous BLE client could not be disconnected")
                return None
            self.address = self.client.address
            # If a client is provided it surely does not have disconnect callback
            # so recreate it as set_disconnected_callback can't be used anymore ...
            self.client = BleakClient(
                self._user_provided_device if self._user_provided_device is not None else self.address,
                disconnected_callback=self.handle_disconnect,
            )
        elif self.device:
            logger.debug("Directly using a passed device.")
            self.client = BleakClient(self.device, disconnected_callback=self.handle_disconnect)
            self.address = self.client.address
        else:

            def match_meshcore_device(d: BLEDevice, adv: AdvertisementData):
                """Filter to match MeshCore devices."""
                if adv.local_name and adv.local_name.startswith("MeshCore"):
                    if self.address is None or self.address in adv.local_name:
                        return True
                if d and d.address == self.address:
                    return True
                return False

            if self.address is None or ":" not in self.address:
                logger.info("Scanning for devices...")
                device = await BleakScanner.find_device_by_filter(match_meshcore_device)
                if device is None:
                    logger.warning("No MeshCore device found during scan.")
                    return None
                logger.info(f"Found device: {device}")
                self.client = BleakClient(
                    device, disconnected_callback=self.handle_disconnect
                )
                self.address = self.client.address
            else:
                logger.debug("Connecting using provided address")
                self.client = BleakClient(
                    self.address, disconnected_callback=self.handle_disconnect
                )

        try:
            # The attempt works on this client from here on; handle_disconnect
            # compares against this reference, not self.client, because the
            # callback can reset self.client before the attempt returns.
            client = self.client
            self._connect_client = client
            await client.connect()
            if self._deferred_release is client or self.client is not client:
                return None

            # Perform pairing if PIN is provided
            if self.pin is not None:
                logger.debug(f"Attempting BLE pairing with PIN")
                try:
                    await asyncio.wait_for(client.pair(), self.SETUP_TIMEOUT)
                    logger.info("BLE pairing successful")
                except Exception as e:
                    logger.error(f"BLE pairing failed: {e}")
                    # A failed pairing leaves the transport in a half-usable
                    # state — re-raise so the caller gets a clean failure
                    # instead of a silently degraded connection.
                    raise
                if self._deferred_release is client or self.client is not client:
                    return None

        except BleakDeviceNotFoundError:
            return None
        except (TimeoutError, asyncio.TimeoutError):
            return None

        try:
            await asyncio.wait_for(
                client.start_notify(UART_TX_CHAR_UUID, self.handle_rx),
                timeout=self.SETUP_TIMEOUT,
            )
        except (AttributeError, TimeoutError, asyncio.TimeoutError):
            logger.info("Connection is not established, need to restart it")
            logger.debug("in ble_cx.connect()")
            return None

        if self._deferred_release is client or self.client is not client:
            return None
        nus = client.services.get_service(UART_SERVICE_UUID)
        if nus is None:
            logger.error("Could not find UART service")
            return None
        self.rx_char = nus.get_characteristic(UART_RX_CHAR_UUID)
        if self.rx_char is None:
            logger.error("Could not find UART RX characteristic")
            return None

        logger.info("BLE Connection started")
        return self.address

    def handle_disconnect(self, client: BleakClient):
        """Callback to handle disconnection"""
        logger.debug(
            f"BLE device disconnected: {client.address} (is_connected: {client.is_connected})"
        )
        # Release the client that dropped -- the one bleak passes, not
        # self.client -- so its notify session doesn't outlive the link.
        # Not while a connect() is in flight on that same client: on Linux
        # bleak releases the client's D-Bus connection only in disconnect(),
        # so releasing now pulls the bus out from under the running
        # connect() and its next D-Bus call fails ('NoneType' object has no
        # attribute 'call', 'Failed to cancel connection', [Errno 9] Bad
        # file descriptor). Defer the release to the end of the attempt.
        # Compare against the recorded in-flight client, not self.client:
        # this callback resets self.client when it returns, so a second drop
        # of the same client (bleak's connect() retry re-established the
        # link and the board dropped it again) would otherwise find
        # self.client already reset and release under the live retry.
        if self._live_release is not None and client is self._live_release[0]:
            # The tracked teardown already owns this client's release.
            return
        if self._connecting and client is self._connect_client:
            self._deferred_release = client
        else:
            self._spawn_background(self._release_dropped_client(client))

        # An abandoned client may release its own resources but no longer
        # owns transport state or the manager's disconnect notification.
        if client is not self.client:
            return

        self._reset_client()
        if self._disconnect_callback:
            self._spawn_background(self._disconnect_callback("ble_disconnect"))

    def _reset_client(self):
        self.rx_char = None
        # Reset the address/client/device we found to what user specified
        # this allows to reconnect to the same device
        self.address = self._user_provided_address
        self.client = self._user_provided_client
        self.device = self._user_provided_device

        # Re-register disconnect callback on the reset client so subsequent
        # disconnects after a reconnect cycle are still detected.
        if self.client is not None and hasattr(self.client, 'set_disconnected_callback'):
            try:
                self.client.set_disconnected_callback(self.handle_disconnect)
            except Exception:
                # set_disconnected_callback may not be available on all bleak
                # versions; the next connect() call will re-create the client
                # with the callback anyway.
                pass

    def set_disconnect_callback(self, callback):
        """Set callback to handle disconnections."""
        self._disconnect_callback = callback

    def set_reader(self, reader):
        self.reader = reader

    def handle_rx(self, _: BleakGATTCharacteristic, data: bytearray):
        if self.reader is not None:
            self._spawn_background(self.reader.handle_rx(data))

    async def _write_locked(self, data):
        async with self._write_lock:
            await self.client.write_gatt_char(self.rx_char, bytes(data), response=True)

    async def send(self, data):
        if not self.client:
            logger.error("Client is not connected")
            if self._disconnect_callback:
                await self._disconnect_callback("ble_transport_lost")
            return False
        if not self.rx_char:
            logger.error("RX characteristic not found")
            return False
        # Bound the whole acquire-plus-write. A stalled write has been seen to
        # hang for minutes, and CommandHandler's own timeout does not cover this
        # -- it starts only after _sender_func returns -- so without a bound the
        # serialising lock would queue every other command behind the stall
        # indefinitely, with nothing logged and no disconnect raised. Turning one
        # hung command into a silent whole-client stall would be worse than the
        # overlap the lock exists to prevent.
        try:
            await asyncio.wait_for(self._write_locked(data), timeout=self.WRITE_TIMEOUT)
        except asyncio.TimeoutError:
            # Do not simply release and carry on: the underlying write may still
            # be in flight, and a second write racing it re-creates the exact
            # overlap that kills the link. Tear the connection down so the
            # reconnect path takes over -- bounded and self-healing.
            logger.warning(f"BLE write timed out after {self.WRITE_TIMEOUT}s")
            if self._disconnect_callback:
                await self._disconnect_callback("ble_write_timeout")
            return False
        except Exception as exc:
            logger.warning(f"BLE write failed: {exc}")
            if self._disconnect_callback:
                await self._disconnect_callback(f"ble_write_failed: {exc}")
            return False

    async def disconnect(self):
        """Disconnect from the BLE device after any in-flight setup settles."""
        closed = False
        try:
            async with self._connect_lock:
                if not await self._finish_live_release():
                    raise TimeoutError("Previous BLE client release is still unsettled")
                client = self.client
                if client is not None and client.is_connected:
                    self.rx_char = None
                    release = self._spawn_background(self._release_dropped_client(client))
                    try:
                        settled = await self._settle_live_release(client, release)
                        if release.done():
                            error = release.result()
                            if error is not None:
                                raise error
                        if not settled:
                            if not release.done():
                                raise TimeoutError("BLE client release is still unsettled")
                            raise ConnectionError("BLE client remains connected after disconnect")
                        logger.debug("BLE Connection closed")
                    finally:
                        if self._live_release is None and not client.is_connected:
                            self._reset_client()
                            closed = True
                else:
                    self.rx_char = None
                    if client is not None:
                        self._reset_client()
        finally:
            # Notify closure while the manager still owns manual stop, even
            # when the native disconnect raised after closing the link. Do
            # not schedule a second release via the retiring client's callback.
            if closed and self._disconnect_callback:
                await self._disconnect_callback("ble_disconnect")
