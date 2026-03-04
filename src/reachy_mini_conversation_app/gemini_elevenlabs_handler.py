"""Conversation handler using Gemini Live API (STT + LLM) and ElevenLabs v3 (TTS)."""

import json
import asyncio
import logging
from typing import Any, Final, Tuple, Optional

import numpy as np
from fastrtc import AdditionalOutputs, AsyncStreamHandler, wait_for_item, audio_to_int16
from numpy.typing import NDArray
from scipy.signal import resample as scipy_resample

from reachy_mini_conversation_app.config import config
from reachy_mini_conversation_app.prompts import get_session_voice, get_session_instructions
from reachy_mini_conversation_app.handler_base import ConversationHandler
from reachy_mini_conversation_app.tools.core_tools import (
    ToolDependencies,
    get_tool_specs_gemini,
    dispatch_tool_call_gemini,
)


logger = logging.getLogger(__name__)

GEMINI_INPUT_SAMPLE_RATE: Final[int] = 16000
ELEVENLABS_OUTPUT_SAMPLE_RATE: Final[int] = 24000

# Audio tag instructions appended to system prompt for ElevenLabs v3
AUDIO_TAG_INSTRUCTIONS = (
    "\n\nYou may use ElevenLabs audio tags to express emotion in your responses. "
    "Available tags: [excited], [calm], [whispers], [sighs], [laughs], [sarcastic], [tired], [sad]. "
    "Use them naturally inline, e.g. '[excited] That is incredible!' "
    "Do not overuse them — only when the emotion genuinely fits."
)

# Gemini 2.5 Flash pricing (as of early 2026)
GEMINI_INPUT_COST_PER_1M = 0.30
GEMINI_OUTPUT_COST_PER_1M = 2.50


class GeminiElevenLabsHandler(ConversationHandler, AsyncStreamHandler):
    """Conversation handler: Gemini Live API for STT+LLM, ElevenLabs v3 for TTS."""

    def __init__(self, deps: ToolDependencies, gradio_mode: bool = False, instance_path: Optional[str] = None):
        """Initialize the handler."""
        super().__init__(
            expected_layout="mono",
            output_sample_rate=ELEVENLABS_OUTPUT_SAMPLE_RATE,
            input_sample_rate=GEMINI_INPUT_SAMPLE_RATE,
        )

        self.deps = deps
        self.gradio_mode = gradio_mode
        self.instance_path = instance_path

        self.output_queue: "asyncio.Queue[Tuple[int, NDArray[np.int16]] | AdditionalOutputs]" = asyncio.Queue()

        self.last_activity_time = 0.0
        self.start_time = 0.0
        self.is_idle_tool_call = False

        # Gemini session
        self._session: Any = None
        self._session_task: asyncio.Task[None] | None = None
        self._receive_task: asyncio.Task[None] | None = None

        # ElevenLabs client
        self._tts_client: Any = None
        self._tts_stream_task: asyncio.Task[None] | None = None
        self._tts_cancel_event = asyncio.Event()

        # Debouncing for partial transcripts
        self.partial_transcript_task: asyncio.Task[None] | None = None
        self.partial_transcript_sequence: int = 0
        self.partial_debounce_delay = 0.5

        # Lifecycle
        self._shutdown_requested: bool = False
        self._connected_event: asyncio.Event = asyncio.Event()

        # Cost tracking
        self.cumulative_cost: float = 0.0

    def copy(self) -> "GeminiElevenLabsHandler":
        """Create a copy of the handler."""
        return GeminiElevenLabsHandler(self.deps, self.gradio_mode, self.instance_path)

    # ------------------------------------------------------------------
    # Startup
    # ------------------------------------------------------------------

    async def start_up(self) -> None:
        """Start the Gemini Live session and ElevenLabs TTS client."""
        loop = asyncio.get_event_loop()
        self.last_activity_time = loop.time()
        self.start_time = loop.time()

        # Lazy import to avoid loading these SDKs unless this handler is selected
        try:
            from google import genai
            from google.genai import types  # noqa: F401
        except ImportError as e:
            raise ImportError(
                "To use --speech-provider gemini_elevenlabs, install extras: "
                "pip install '.[gemini_elevenlabs]'"
            ) from e

        try:
            from elevenlabs.client import AsyncElevenLabs
        except ImportError as e:
            raise ImportError(
                "To use --speech-provider gemini_elevenlabs, install extras: "
                "pip install '.[gemini_elevenlabs]'"
            ) from e

        # Init ElevenLabs async client
        api_key = config.ELEVENLABS_API_KEY
        if not api_key:
            logger.warning("ELEVENLABS_API_KEY not set; TTS will fail.")
        self._tts_client = AsyncElevenLabs(api_key=api_key or "DUMMY")

        # Init Gemini client
        google_key = config.GOOGLE_API_KEY
        if not google_key:
            logger.warning("GOOGLE_API_KEY not set; Gemini session will fail.")
        self._genai_client = genai.Client(api_key=google_key or "DUMMY")

        await self._start_gemini_session()

    async def _start_gemini_session(self) -> None:
        """Open a Gemini Live API session."""
        instructions = get_session_instructions() + AUDIO_TAG_INSTRUCTIONS
        tool_specs = get_tool_specs_gemini()

        live_config: dict[str, Any] = {
            "response_modalities": ["TEXT"],
            "system_instruction": instructions,
            "input_audio_transcription": {},
        }

        if tool_specs:
            live_config["tools"] = [{"function_declarations": tool_specs}]

        try:
            session = await self._genai_client.aio.live.connect(
                model="gemini-2.5-flash-preview-native-audio",
                config=live_config,
            )
            self._session = session
            self._connected_event.set()
            logger.info("Gemini Live session connected")

            # Start the receive loop
            self._receive_task = asyncio.create_task(
                self._gemini_receive_loop(), name="gemini-receive"
            )
        except Exception:
            logger.exception("Failed to connect Gemini Live session")
            self._session = None

    # ------------------------------------------------------------------
    # Gemini receive loop
    # ------------------------------------------------------------------

    async def _gemini_receive_loop(self) -> None:
        """Process events from the Gemini Live session."""
        if self._session is None:
            return

        accumulated_text = ""

        try:
            async for response in self._session.receive():
                if self._shutdown_requested:
                    break

                # --- Interruption ---
                if response.server_content and getattr(response.server_content, "interrupted", False):
                    logger.debug("Gemini: user interrupted")
                    await self._cancel_tts()
                    if hasattr(self, "_clear_queue") and callable(self._clear_queue):
                        self._clear_queue()
                    accumulated_text = ""
                    continue

                # --- Input transcription (user speech) ---
                if response.server_content and getattr(response.server_content, "input_transcription", None):
                    transcript = response.server_content.input_transcription.text
                    if transcript:
                        self.partial_transcript_sequence += 1
                        current_seq = self.partial_transcript_sequence
                        if self.partial_transcript_task and not self.partial_transcript_task.done():
                            self.partial_transcript_task.cancel()
                            try:
                                await self.partial_transcript_task
                            except asyncio.CancelledError:
                                pass
                        self.partial_transcript_task = asyncio.create_task(
                            self._emit_debounced_partial(transcript, current_seq)
                        )

                # --- Text response from model ---
                if response.server_content and getattr(response.server_content, "model_turn", None):
                    for part in response.server_content.model_turn.parts:
                        if hasattr(part, "text") and part.text:
                            accumulated_text += part.text

                # --- Turn complete ---
                if response.server_content and getattr(response.server_content, "turn_complete", False):
                    if accumulated_text.strip():
                        # Emit assistant transcript to UI
                        await self.output_queue.put(
                            AdditionalOutputs({"role": "assistant", "content": accumulated_text})
                        )
                        # Stream through ElevenLabs TTS
                        text_to_speak = accumulated_text
                        accumulated_text = ""
                        asyncio.create_task(self._stream_tts(text_to_speak))
                    else:
                        accumulated_text = ""

                # --- Tool calls ---
                if response.tool_call:
                    await self._handle_tool_calls(response.tool_call)

                # --- Usage metadata ---
                if getattr(response, "usage_metadata", None):
                    meta = response.usage_metadata
                    total = getattr(meta, "total_token_count", 0) or 0
                    # Approximate cost split (Gemini doesn't separate input/output in usage_metadata)
                    cost = total * GEMINI_OUTPUT_COST_PER_1M / 1e6
                    self.cumulative_cost += cost
                    logger.debug("Gemini tokens: %d | Cost: $%.4f | Cumulative: $%.4f", total, cost, self.cumulative_cost)

        except Exception:
            if not self._shutdown_requested:
                logger.exception("Gemini receive loop error")

    # ------------------------------------------------------------------
    # Tool calling
    # ------------------------------------------------------------------

    async def _handle_tool_calls(self, tool_call: Any) -> None:
        """Dispatch Gemini tool calls and send results back."""
        from google.genai import types

        function_responses = []
        for fc in tool_call.function_calls:
            tool_name = fc.name
            args = dict(fc.args) if fc.args else {}
            call_id = fc.id

            logger.debug("Tool call: %s(%s)", tool_name, args)

            try:
                result = await dispatch_tool_call_gemini(tool_name, args, self.deps)
            except Exception as e:
                logger.error("Tool '%s' failed: %s", tool_name, e)
                result = {"error": str(e)}

            function_responses.append(
                types.FunctionResponse(
                    id=call_id,
                    name=tool_name,
                    response=result,
                )
            )

            # Emit tool result to UI
            await self.output_queue.put(
                AdditionalOutputs({
                    "role": "assistant",
                    "content": json.dumps(result),
                    "metadata": {"title": f"🛠️ Used tool {tool_name}", "status": "done"},
                })
            )

        # Send results back to Gemini
        if function_responses and self._session:
            await self._session.send_tool_response(function_responses=function_responses)

        # Reset head wobbler after tool calls
        if self.deps.head_wobbler is not None:
            self.deps.head_wobbler.reset()

        # Idle tool calls should not trigger speech
        if self.is_idle_tool_call:
            self.is_idle_tool_call = False

    # ------------------------------------------------------------------
    # ElevenLabs TTS streaming
    # ------------------------------------------------------------------

    async def _stream_tts(self, text: str) -> None:
        """Stream text through ElevenLabs v3 TTS and feed audio to output."""
        if not self._tts_client or not text.strip():
            return

        self._tts_cancel_event.clear()

        voice_name = get_session_voice()
        voice_id = config.ELEVENLABS_VOICE_MAP.get(voice_name, voice_name)

        try:
            audio_stream = await self._tts_client.text_to_speech.stream(
                voice_id=voice_id,
                text=text,
                model_id=config.ELEVENLABS_MODEL,
                output_format="pcm_24000",
            )

            async for chunk in audio_stream:
                if self._tts_cancel_event.is_set():
                    logger.debug("TTS stream cancelled")
                    break

                if isinstance(chunk, bytes) and len(chunk) > 0:
                    audio_data = np.frombuffer(chunk, dtype=np.int16).reshape(1, -1)

                    # Feed to head wobbler for speech-reactive motion
                    if self.deps.head_wobbler is not None:
                        self.deps.head_wobbler.feed_pcm(
                            audio_data.squeeze(0), ELEVENLABS_OUTPUT_SAMPLE_RATE
                        )

                    self.last_activity_time = asyncio.get_event_loop().time()

                    await self.output_queue.put(
                        (ELEVENLABS_OUTPUT_SAMPLE_RATE, audio_data)
                    )

        except Exception:
            if not self._tts_cancel_event.is_set():
                logger.exception("ElevenLabs TTS streaming error")

    async def _cancel_tts(self) -> None:
        """Cancel any ongoing TTS stream and flush output queue."""
        self._tts_cancel_event.set()

        # Flush audio from output queue
        flushed = 0
        while not self.output_queue.empty():
            try:
                item = self.output_queue.get_nowait()
                if not isinstance(item, AdditionalOutputs):
                    flushed += 1
            except asyncio.QueueEmpty:
                break
        if flushed:
            logger.debug("Flushed %d audio frames from output queue", flushed)

        # Reset head wobbler
        if self.deps.head_wobbler is not None:
            self.deps.head_wobbler.reset()

    # ------------------------------------------------------------------
    # Partial transcript debouncing
    # ------------------------------------------------------------------

    async def _emit_debounced_partial(self, transcript: str, sequence: int) -> None:
        """Emit partial transcript after debounce delay."""
        try:
            await asyncio.sleep(self.partial_debounce_delay)
            if self.partial_transcript_sequence == sequence:
                await self.output_queue.put(
                    AdditionalOutputs({"role": "user_partial", "content": transcript})
                )
        except asyncio.CancelledError:
            raise

    # ------------------------------------------------------------------
    # Audio I/O (called by fastrtc Stream)
    # ------------------------------------------------------------------

    async def receive(self, frame: Tuple[int, NDArray[np.int16]]) -> None:
        """Receive audio from microphone and send to Gemini."""
        if not self._session:
            return

        input_sample_rate, audio_frame = frame

        # Reshape stereo → mono if needed
        if audio_frame.ndim == 2:
            if audio_frame.shape[1] > audio_frame.shape[0]:
                audio_frame = audio_frame.T
            if audio_frame.shape[1] > 1:
                audio_frame = audio_frame[:, 0]

        # Resample to Gemini's expected 16kHz
        if input_sample_rate != GEMINI_INPUT_SAMPLE_RATE:
            audio_frame = scipy_resample(
                audio_frame, int(len(audio_frame) * GEMINI_INPUT_SAMPLE_RATE / input_sample_rate)
            )

        audio_frame = audio_to_int16(audio_frame)

        try:
            from google.genai import types

            await self._session.send_realtime_input(
                audio=types.Blob(
                    data=audio_frame.tobytes(),
                    mime_type=f"audio/pcm;rate={GEMINI_INPUT_SAMPLE_RATE}",
                )
            )
        except Exception as e:
            logger.debug("Dropping audio frame: %s", e)

    async def emit(self) -> Tuple[int, NDArray[np.int16]] | AdditionalOutputs | None:
        """Emit audio frame or UI event."""
        # Handle idle detection
        loop = asyncio.get_event_loop()
        idle_duration = loop.time() - self.last_activity_time
        if idle_duration > 15.0 and self.deps.movement_manager.is_idle():
            try:
                await self.send_idle_signal(idle_duration)
            except Exception as e:
                logger.warning("Idle signal skipped: %s", e)
                return None
            self.last_activity_time = loop.time()

        return await wait_for_item(self.output_queue)  # type: ignore[no-any-return]

    # ------------------------------------------------------------------
    # Idle signal
    # ------------------------------------------------------------------

    async def send_idle_signal(self, idle_duration: float) -> None:
        """Send an idle signal to Gemini to trigger creative tool use."""
        if not self._session:
            return

        self.is_idle_tool_call = True
        msg = (
            f"[Idle time update: No activity for {idle_duration:.1f}s] "
            "You've been idle for a while. Feel free to get creative - "
            "dance, show an emotion, look around, do nothing, or just be yourself! "
            "You MUST respond with function calls only - no speech or text."
        )

        await self._session.send_client_content(
            turns={"role": "user", "parts": [{"text": msg}]},
            turn_complete=True,
        )

    # ------------------------------------------------------------------
    # Personality switching
    # ------------------------------------------------------------------

    async def apply_personality(self, profile: str | None) -> str:
        """Apply a new personality by reconnecting the Gemini session."""
        try:
            from reachy_mini_conversation_app.config import set_custom_profile

            set_custom_profile(profile)
            logger.info("Set custom profile to %r", profile)

            # Reconnect Gemini session with new instructions
            if self._session:
                try:
                    await self._session.close()
                except Exception:
                    pass
                self._session = None

            if self._receive_task and not self._receive_task.done():
                self._receive_task.cancel()
                try:
                    await self._receive_task
                except asyncio.CancelledError:
                    pass

            self._connected_event.clear()
            await self._start_gemini_session()
            return "Applied personality and reconnected Gemini session."
        except Exception as e:
            logger.error("Error applying personality: %s", e)
            return f"Failed to apply personality: {e}"

    # ------------------------------------------------------------------
    # Voice listing
    # ------------------------------------------------------------------

    async def get_available_voices(self) -> list[str]:
        """Return available voices based on ElevenLabs voice map."""
        return list(config.ELEVENLABS_VOICE_MAP.keys())

    # ------------------------------------------------------------------
    # Shutdown
    # ------------------------------------------------------------------

    async def shutdown(self) -> None:
        """Shut down the handler."""
        self._shutdown_requested = True

        # Cancel pending tasks
        if self.partial_transcript_task and not self.partial_transcript_task.done():
            self.partial_transcript_task.cancel()
            try:
                await self.partial_transcript_task
            except asyncio.CancelledError:
                pass

        await self._cancel_tts()

        if self._receive_task and not self._receive_task.done():
            self._receive_task.cancel()
            try:
                await self._receive_task
            except asyncio.CancelledError:
                pass

        if self._session:
            try:
                await self._session.close()
            except Exception as e:
                logger.debug("Session close ignored: %s", e)
            finally:
                self._session = None

        while not self.output_queue.empty():
            try:
                self.output_queue.get_nowait()
            except asyncio.QueueEmpty:
                break
