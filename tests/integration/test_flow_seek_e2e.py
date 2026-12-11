"""
End-to-end: a seek while a flow-mode player plays a long track moves its audio and position.

Boots the hermetic server (fake `test` music provider + demo players), plays a four-hour
track on a flow-mode player and keeps that session's flow stream being consumed, as a
playing speaker does. It then seeks an hour in and reads the flow stream of the new session.
The fake source encodes the media second of every PCM chunk it produces, so the audio the
player receives after the seek tells where it starts.
"""

from __future__ import annotations

import asyncio
import struct
import time
from collections.abc import AsyncGenerator, Callable
from contextlib import aclosing, suppress
from typing import TYPE_CHECKING, cast
from unittest.mock import PropertyMock, patch

import pytest
from music_assistant_models.enums import ContentType, PlaybackState
from music_assistant_models.media_items import AudioFormat

from music_assistant.mass import MusicAssistant
from music_assistant.models.music_provider import MusicProvider
from music_assistant.models.player import Player

from .conftest import demo_players, wait_for

if TYPE_CHECKING:
    from music_assistant_models.streamdetails import StreamDetails

TRACK_DURATION = 4 * 3600
SEEK_TARGET = 3700
PCM_FORMAT = AudioFormat(
    content_type=ContentType.PCM_S16LE, sample_rate=44100, bit_depth=16, channels=2
)


def _encode_second(second: int) -> int:
    """
    Return the DC sample value that marks audio of the given media second (10 s resolution).

    :param second: Media second the audio belongs to.
    """
    return 100 + second // 10


def _decode_second(pcm: bytes) -> int:
    """
    Return the media second (10 s resolution) a 16-bit PCM chunk was encoded with.

    :param pcm: PCM chunk produced from the fake source.
    """
    (value,) = struct.unpack_from("<h", pcm, 0)
    return (int(value) - 100) * 10


def _fake_media_stream(requests: list[int]) -> Callable[..., AsyncGenerator[bytes]]:
    """
    Return a get_media_stream replacement whose PCM encodes its media position.

    :param requests: Receives the seek position of every source request.
    """

    async def _media_stream(
        streamdetails: StreamDetails,  # noqa: ARG001
        pcm_format: AudioFormat,
        seek_position: int = 0,
        filter_params: list[str] | None = None,  # noqa: ARG001
        chunk_seconds: float = 1.0,  # noqa: ARG001
        source_wait_timeout: float | None = None,  # noqa: ARG001
    ) -> AsyncGenerator[bytes]:
        requests.append(seek_position)
        for second in range(seek_position, TRACK_DURATION):
            sample = struct.pack("<h", _encode_second(second))
            yield sample * pcm_format.sample_rate * pcm_format.channels
            await asyncio.sleep(0)

    return _media_stream


async def _play_flow_stream(
    mass: MusicAssistant, queue_id: str, player: Player
) -> tuple[bytes, asyncio.Task[None]]:
    """
    Consume the queue's current flow stream at a steady pace, like a playing speaker.

    :param mass: The MusicAssistant instance.
    :param queue_id: Queue whose current flow session is played.
    :param player: Player the flow stream is sent to.
    :return: The first audio chunk and the task that keeps consuming the stream.
    """
    first_chunk: asyncio.Future[bytes] = asyncio.get_running_loop().create_future()
    queue = mass.player_queues.get(queue_id)
    assert queue is not None
    assert queue.current_item is not None
    flow = mass.streams.audio.get_queue_flow_stream(
        queue=queue,
        start_queue_item=queue.current_item,
        pcm_format=PCM_FORMAT,
        session_id=mass.player_queues.queue_data(queue_id).session_id,
        protocol_player=player,
    )

    async def _consume() -> None:
        async with aclosing(flow):
            async for chunk in flow:
                if not first_chunk.done():
                    first_chunk.set_result(chunk)
                await asyncio.sleep(0.05)

    task = asyncio.create_task(_consume())
    return await asyncio.wait_for(first_chunk, timeout=10), task


def _report_elapsed(player: Player, elapsed: float) -> None:
    """
    Make the player report a position within the stream it plays.

    :param player: The demo player that reports.
    :param elapsed: Seconds played of its current stream.
    """
    player._attr_elapsed_time = elapsed
    player._attr_elapsed_time_last_updated = time.time()
    player.update_state()


@pytest.mark.asyncio
async def test_seek_during_flow_playback_moves_audio_and_position(
    e2e_mass: MusicAssistant,
) -> None:
    """A seek on a playing flow-mode queue restarts the audio and the position at its target."""
    mass = e2e_mass
    player = demo_players(mass)[0]
    queue_id = player.player_id
    requests: list[int] = []
    test_prov = cast("MusicProvider", mass.get_provider("test"))
    track = await test_prov.get_track("0_0_0")
    track.duration = TRACK_DURATION
    playing: list[asyncio.Task[None]] = []
    with (
        patch.object(type(player), "flow_mode", new_callable=PropertyMock, return_value=True),
        patch.object(mass.streams.audio, "get_media_stream", _fake_media_stream(requests)),
        patch.object(mass.streams, "source_normalizes_audio", return_value=True),
    ):
        try:
            await mass.player_queues.play_media(queue_id, track)
            queue = mass.player_queues.get(queue_id)
            assert queue is not None
            assert await wait_for(lambda: queue.state == PlaybackState.PLAYING)
            first_session = mass.player_queues.queue_data(queue_id).session_id

            chunk, task = await _play_flow_stream(mass, queue_id, player)
            playing.append(task)
            assert _decode_second(chunk) == 0
            _report_elapsed(player, 30)
            assert await wait_for(lambda: 25 < queue.corrected_elapsed_time < 40)

            await mass.player_queues.seek(queue_id, SEEK_TARGET)

            assert mass.player_queues.queue_data(queue_id).session_id != first_session
            chunk, task = await _play_flow_stream(mass, queue_id, player)
            playing.append(task)
            assert _decode_second(chunk) == SEEK_TARGET, (
                f"audio after the seek starts at {_decode_second(chunk)} s "
                f"(source requests: {requests})"
            )
            _report_elapsed(player, 5)
            assert await wait_for(
                lambda: SEEK_TARGET + 4 < queue.corrected_elapsed_time < SEEK_TARGET + 15
            ), queue.corrected_elapsed_time
        finally:
            for task in playing:
                task.cancel()
                with suppress(asyncio.CancelledError):
                    await task
