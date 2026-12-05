"""A link drop while connect() is in flight does not release the client's
D-Bus connection under the running connect() (the a66dab8 follow-up).

On Linux, bleak releases a client's D-Bus connection only in disconnect().
When a link drops while BLEConnection.connect() is still working on that
client, the background release called disconnect() concurrently with the
in-flight connect(): the next D-Bus call of the attempt ran on a released
bus ('NoneType' object has no attribute 'call'), bleak's cancel path warned
'Failed to cancel connection' with an empty error, and pending calls failed
with '[Errno 9] Bad file descriptor'. The release is now deferred to the end
of the attempt.
"""
import asyncio
from unittest.mock import MagicMock, patch

import pytest

from meshcore.ble_cx import BLEConnection

pytestmark = pytest.mark.asyncio

ADDRESS = "AA:BB:CC:DD:EE:FF"


class StubClient:
    """Stands in for a BleakClient, counting its disconnect() calls."""

    def __init__(self, address, disconnected_callback=None):
        self.address = address
        self.is_connected = False
        self.disconnected_callback = disconnected_callback
        self.disconnect_calls = 0
        self.disconnect_calls_at_drop = None
        self.services = MagicMock()

    async def connect(self):
        self.is_connected = True

    async def start_notify(self, uuid, callback):
        pass

    async def disconnect(self):
        # As bleak does: the callback runs only for a link that was up, and a
        # second call does nothing to the device.
        self.disconnect_calls += 1
        if self.is_connected:
            self.drop()

    def drop(self):
        """The link drops, and bleak calls the disconnected callback."""
        self.is_connected = False
        self.disconnect_calls_at_drop = self.disconnect_calls
        self.disconnected_callback(self)


class DroppingWhileConnectingClient(StubClient):
    """A client whose link drops before its own connect() finishes."""

    async def connect(self):
        self.is_connected = True
        # bleak reports the drop while the connect attempt is still in
        # flight: the disconnected callback runs inside this coroutine.
        self.drop()
        await asyncio.sleep(0)


class Clients:
    """Replaces BleakClient: hands out one client in turn, and keeps them."""

    def __init__(self, *kinds):
        self.kinds = list(kinds)
        self.made = []

    def __call__(self, address, disconnected_callback=None):
        client = self.kinds.pop(0)(address, disconnected_callback)
        self.made.append(client)
        return client


async def settle(cx):
    """Waits for the connection's background tasks."""
    while cx._background_tasks:
        await asyncio.gather(*cx._background_tasks)


async def test_a_drop_while_connect_is_in_flight_releases_nothing_under_the_attempt():
    with patch(
        "meshcore.ble_cx.BleakClient", Clients(DroppingWhileConnectingClient)
    ) as clients:
        cx = BLEConnection(address=ADDRESS)
        # The attempt ends in the reconnectable failure the adapter knows:
        # the drop reset the client mid-flight, so start_notify sees no
        # client and connect() reports failure without raising.
        assert await cx.connect() is None

        client = clients.made[0]
        # Nothing was released while the attempt was running.
        assert client.disconnect_calls_at_drop == 0
        assert client.disconnect_calls == 0

        # The deferred release runs once the attempt has finished.
        await settle(cx)
        assert client.disconnect_calls == 1


async def test_a_drop_after_a_finished_connect_still_releases_at_once():
    with patch("meshcore.ble_cx.BleakClient", Clients(StubClient)) as clients:
        cx = BLEConnection(address=ADDRESS)
        assert await cx.connect() == ADDRESS
        client = clients.made[0]

        client.drop()
        await settle(cx)

    assert client.disconnect_calls == 1
    assert client.disconnect_calls_at_drop == 0


async def test_a_failed_attempt_still_flushes_a_deferred_release():
    with patch(
        "meshcore.ble_cx.BleakClient", Clients(DroppingWhileConnectingClient)
    ) as clients:
        cx = BLEConnection(address=ADDRESS)
        await cx.connect()

        # Whatever way the attempt ends, the deferred client is released.
        await settle(cx)
        assert clients.made[0].disconnect_calls == 1
        assert cx._deferred_release is None
