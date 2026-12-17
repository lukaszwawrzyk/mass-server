"""Tests that play_media can fade in the playback it starts, once."""

from __future__ import annotations

import time
from unittest.mock import AsyncMock, MagicMock, Mock

from music_assistant_models.player_queue import PlayerQueue
from music_assistant_models.queue_item import QueueItem

from music_assistant.controllers.player_queues import PlayerQueuesController
from music_assistant.controllers.player_queues.state import PlayerQueueData

QUEUE_ID = "q1"


def _controller() -> tuple[PlayerQueuesController, PlayerQueueData, AsyncMock]:
    """Build a bare controller whose play_media starts its first item through play_index."""
    ctrl = PlayerQueuesController.__new__(PlayerQueuesController)
    queue = PlayerQueue(queue_id=QUEUE_ID, active=True, display_name="Q1", available=True, items=1)
    queue.elapsed_time_last_updated = time.time()
    queue_data = PlayerQueueData(queue=queue)
    queue_data.items = [
        QueueItem(queue_id=QUEUE_ID, queue_item_id="first", name="first", duration=200)
    ]
    ctrl._queue_data = {QUEUE_ID: queue_data}
    ctrl.signal_update = Mock()  # type: ignore[method-assign]
    ctrl._check_player_permission = Mock()  # type: ignore[method-assign]
    ctrl._set_transitioning = Mock()  # type: ignore[method-assign]
    ctrl._load_item = AsyncMock()  # type: ignore[method-assign]
    ctrl._get_next_index = Mock(return_value=None)  # type: ignore[method-assign]
    ctrl.player_media_from_queue_item = AsyncMock()  # type: ignore[method-assign]
    ctrl.get = Mock(return_value=queue)  # type: ignore[method-assign]
    ctrl.mass = MagicMock()
    ctrl.mass.players._audio_source_owner = Mock(side_effect=lambda player: player)
    ctrl.mass.players.play_media = AsyncMock()
    ctrl.logger = MagicMock()
    started = AsyncMock()

    async def _handle_play_media(queue_id: str, *_args: object) -> None:
        # what play/replace does once the new items are in: start the first one
        await started()
        await ctrl.play_index(queue_id, 0)

    ctrl._handle_play_media = _handle_play_media  # type: ignore[method-assign]
    return ctrl, queue_data, started


def _loaded_with_fade_in(ctrl: PlayerQueuesController) -> list[bool]:
    load = ctrl._load_item
    assert isinstance(load, AsyncMock)
    return [call.kwargs["fade_in"] for call in load.await_args_list]


async def test_play_media_fades_in_the_playback_it_starts() -> None:
    """A fade-in request reaches the stream of the item play_media starts."""
    ctrl, queue_data, _started = _controller()

    await ctrl.play_media(QUEUE_ID, "library://track/1", fade_in=True)

    assert _loaded_with_fade_in(ctrl) == [True]
    assert queue_data.fade_in_next_start is False


async def test_play_media_starts_without_fade_by_default() -> None:
    """Without the request, starting playback is not faded, as before."""
    ctrl, _queue_data, _started = _controller()

    await ctrl.play_media(QUEUE_ID, "library://track/1")

    assert _loaded_with_fade_in(ctrl) == [False]


async def test_fade_in_does_not_outlive_its_play_media() -> None:
    """A later start (a skip, a seek) is not faded by an earlier play_media request."""
    ctrl, queue_data, _started = _controller()
    ctrl._handle_play_media = AsyncMock()  # type: ignore[method-assign]  # an addition: no start

    await ctrl.play_media(QUEUE_ID, "library://track/1", fade_in=True)
    assert queue_data.fade_in_next_start is False

    await ctrl.play_index(QUEUE_ID, 0)
    assert _loaded_with_fade_in(ctrl) == [False]
