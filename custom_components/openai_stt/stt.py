"""Setting up OpenAISTTProvider."""

from __future__ import annotations

from collections.abc import AsyncIterable
import logging

import voluptuous as vol

from homeassistant.components.stt import (
    AudioBitRates,
    AudioChannels,
    AudioCodecs,
    AudioFormats,
    AudioSampleRates,
    Provider,
    SpeechMetadata,
    SpeechResult,
    SpeechToTextEntity,
)
from homeassistant.config_entries import ConfigEntry
from homeassistant.core import HomeAssistant
from homeassistant.helpers.entity_platform import AddEntitiesCallback
from homeassistant.helpers.aiohttp_client import async_get_clientsession
import homeassistant.helpers.config_validation as cv

from .filters import is_hallucination
from .http_client import OpenAIHTTPClient
from .websocket_client import OpenAIWebSocketClient

_LOGGER = logging.getLogger(__name__)

CONF_API_KEY = "api_key"
CONF_API_URL = "api_url"
CONF_MODEL = "model"
CONF_PROMPT = "prompt"
CONF_TEMP = "temperature"
CONF_REALTIME = "realtime"
CONF_NOISE_REDUCTION = "noise_reduction"
CONF_TIMEOUT = "timeout"
CONF_DROP_HALLUCINATIONS = "drop_hallucinations"

DEFAULT_API_URL = "https://api.openai.com/v1"
DEFAULT_MODEL = "gpt-4o-mini-transcribe"
DEFAULT_PROMPT = ""
DEFAULT_TEMP = 0
DEFAULT_REALTIME = False
DEFAULT_NOISE_REDUCTION = None
# A cold Whisper load behind a model swapper can take 30 s or more.
DEFAULT_TIMEOUT = 120
DEFAULT_DROP_HALLUCINATIONS = True

# OpenAI's own transcription models. Any other name is accepted too, for
# OpenAI-compatible servers (e.g. a LiteLLM proxy with local models).
SUPPORTED_MODELS = [
    "whisper-1",
    "gpt-4o-mini-transcribe",
    "gpt-4o-transcribe",
]

SUPPORTED_NOISE_REDUCTION = [
    None,
    "near_field",
    "far_field",
]

SUPPORTED_LANGUAGES = [
    "af",
    "ar",
    "hy",
    "az",
    "be",
    "bs",
    "bg",
    "ca",
    "zh",
    "hr",
    "cs",
    "da",
    "nl",
    "en",
    "et",
    "fi",
    "fr",
    "gl",
    "de",
    "el",
    "he",
    "hi",
    "hu",
    "is",
    "id",
    "it",
    "ja",
    "kn",
    "kk",
    "ko",
    "lv",
    "lt",
    "mk",
    "ms",
    "mr",
    "mi",
    "ne",
    "no",
    "fa",
    "pl",
    "pt",
    "ro",
    "ru",
    "sr",
    "sk",
    "sl",
    "es",
    "sw",
    "sv",
    "tl",
    "ta",
    "th",
    "tr",
    "uk",
    "ur",
    "vi",
    "cy",
]

MODEL_SCHEMA = cv.string
NOISE_REDUCTION_SCHEMA = vol.In(SUPPORTED_NOISE_REDUCTION)

PLATFORM_SCHEMA = cv.PLATFORM_SCHEMA.extend(
    {
        vol.Required(CONF_API_KEY): cv.string,
        vol.Optional(CONF_API_URL, default=DEFAULT_API_URL): cv.string,
        vol.Optional(CONF_MODEL, default=DEFAULT_MODEL): MODEL_SCHEMA,
        vol.Optional(CONF_PROMPT, default=DEFAULT_PROMPT): cv.string,
        vol.Optional(CONF_TEMP, default=DEFAULT_TEMP): cv.positive_int,
        vol.Optional(CONF_REALTIME, default=DEFAULT_REALTIME): cv.boolean,
        vol.Optional(
            CONF_NOISE_REDUCTION, default=DEFAULT_NOISE_REDUCTION
        ): NOISE_REDUCTION_SCHEMA,
        vol.Optional(CONF_TIMEOUT, default=DEFAULT_TIMEOUT): cv.positive_int,
        vol.Optional(
            CONF_DROP_HALLUCINATIONS, default=DEFAULT_DROP_HALLUCINATIONS
        ): cv.boolean,
    }
)


async def async_get_engine(
    hass: HomeAssistant, config: dict, discovery_info: dict | None = None
) -> OpenAISTTProvider:
    """Return the OpenAI STT provider (YAML `stt:` platform)."""
    return OpenAISTTProvider(hass, config)


async def async_setup_entry(
    hass: HomeAssistant, entry: ConfigEntry, async_add_entities: AddEntitiesCallback
) -> None:
    """Set up an STT entity from a config entry (one per configured model)."""
    async_add_entities([OpenAISTTEntity(hass, entry)])


class OpenAISTT:
    """Transcription shared by the YAML provider and the config-entry entity."""

    def _setup(self, hass: HomeAssistant, conf: dict) -> None:
        self._api_key = conf[CONF_API_KEY]
        self._api_url = conf.get(CONF_API_URL, DEFAULT_API_URL)
        self._model = conf.get(CONF_MODEL, DEFAULT_MODEL)
        self._prompt = conf.get(CONF_PROMPT, DEFAULT_PROMPT)
        self._temperature = conf.get(CONF_TEMP, DEFAULT_TEMP)
        self._realtime = conf.get(CONF_REALTIME, DEFAULT_REALTIME)
        self._noise_reduction = conf.get(CONF_NOISE_REDUCTION, DEFAULT_NOISE_REDUCTION)
        self._timeout = conf.get(CONF_TIMEOUT, DEFAULT_TIMEOUT)
        self._drop_hallucinations = conf.get(
            CONF_DROP_HALLUCINATIONS, DEFAULT_DROP_HALLUCINATIONS
        )
        self._client = self._create_client(hass)

    @property
    def supported_languages(self) -> list[str]:
        """Return a list of supported languages."""
        return SUPPORTED_LANGUAGES

    @property
    def supported_formats(self) -> list[AudioFormats]:
        """Return a list of supported formats."""
        return [AudioFormats.WAV, AudioFormats.OGG]

    @property
    def supported_codecs(self) -> list[AudioCodecs]:
        """Return a list of supported codecs."""
        return [AudioCodecs.PCM, AudioCodecs.OPUS]

    @property
    def supported_bit_rates(self) -> list[AudioBitRates]:
        """Return a list of supported bitrates."""
        return [AudioBitRates.BITRATE_16]

    @property
    def supported_sample_rates(self) -> list[AudioSampleRates]:
        """Return a list of supported samplerates."""
        return [AudioSampleRates.SAMPLERATE_16000]

    @property
    def supported_channels(self) -> list[AudioChannels]:
        """Return a list of supported channels."""
        return [AudioChannels.CHANNEL_MONO]

    def _create_client(self, hass: HomeAssistant):
        """Create and return the appropriate client based on configuration."""
        if self._realtime:
            # Use WebSocket client for OpenAI Realtime API
            return OpenAIWebSocketClient(
                async_get_clientsession(hass),
                self._api_key,
                self._api_url,
                self._model,
                self._prompt,
                self._noise_reduction,
            )

        # Use HTTP client for OpenAI Transcription API
        return OpenAIHTTPClient(
            async_get_clientsession(hass),
            self._api_key,
            self._api_url,
            self._model,
            self._prompt,
            self._temperature,
            self._timeout,
        )

    async def async_process_audio_stream(
        self, metadata: SpeechMetadata, stream: AsyncIterable[bytes]
    ) -> SpeechResult:
        """Process audio stream using the configured method (HTTP or WebSocket)."""
        _LOGGER.debug(
            "Processing audio stream with %s", self._client.__class__.__name__
        )
        result = await self._client.async_process_audio_stream(metadata, stream)
        if (
            self._drop_hallucinations
            and result.text
            and is_hallucination(result.text)
        ):
            # An empty transcript makes the pipeline stop with
            # stt-no-text-recognized instead of sending noise to the agent.
            _LOGGER.info("Dropping hallucinated transcript: %r", result.text)
            return SpeechResult("", result.result)
        return result


class OpenAISTTProvider(OpenAISTT, Provider):
    """The OpenAI STT provider (YAML)."""

    def __init__(self, hass: HomeAssistant, config: dict) -> None:
        """Init OpenAI STT service."""
        self.hass = hass
        self.name = "OpenAI STT"
        self._setup(hass, config)


class OpenAISTTEntity(OpenAISTT, SpeechToTextEntity):
    """An OpenAI-compatible STT engine from a config entry, named after it."""

    def __init__(self, hass: HomeAssistant, entry: ConfigEntry) -> None:
        """Init from the entry's data, with options overriding it."""
        self._attr_name = entry.title
        self._attr_unique_id = entry.entry_id
        self._setup(hass, {**entry.data, **entry.options})
