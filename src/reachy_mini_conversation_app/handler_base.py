"""Abstract base class for conversation handlers."""

import abc
from typing import Tuple

import numpy as np
from fastrtc import AdditionalOutputs
from numpy.typing import NDArray


class ConversationHandler(abc.ABC):
    """Base interface for speech pipeline handlers (OpenAI, Gemini+ElevenLabs, etc.)."""

    cumulative_cost: float

    @abc.abstractmethod
    async def receive(self, frame: Tuple[int, NDArray[np.int16]]) -> None:
        """Ingest a microphone audio frame (sample_rate, audio_data)."""

    @abc.abstractmethod
    async def emit(self) -> Tuple[int, NDArray[np.int16]] | AdditionalOutputs:
        """Produce next speaker audio frame or UI event."""

    @abc.abstractmethod
    async def apply_personality(self, profile: str | None) -> str:
        """Switch personality: update instructions and voice. Return status message."""

    @abc.abstractmethod
    async def shutdown(self) -> None:
        """Gracefully shut down the handler."""
