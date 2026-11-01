"""UI setup: each entry is one STT engine (an OpenAI-compatible server + model)."""

from __future__ import annotations

from typing import Any

import voluptuous as vol

from homeassistant.config_entries import ConfigEntry, ConfigFlow, ConfigFlowResult, OptionsFlow
from homeassistant.const import CONF_NAME
from homeassistant.core import callback

from .stt import (
    CONF_API_KEY,
    CONF_API_URL,
    CONF_DROP_HALLUCINATIONS,
    CONF_MODEL,
    CONF_PROMPT,
    CONF_TEMP,
    CONF_TIMEOUT,
    DEFAULT_API_URL,
    DEFAULT_DROP_HALLUCINATIONS,
    DEFAULT_MODEL,
    DEFAULT_PROMPT,
    DEFAULT_TEMP,
    DEFAULT_TIMEOUT,
)

DOMAIN = "openai_stt"


def _tuning_schema(d: dict[str, Any]) -> dict:
    """Fields that can change after setup (also the options flow)."""
    return {
        vol.Required(CONF_MODEL, default=d.get(CONF_MODEL, DEFAULT_MODEL)): str,
        vol.Optional(CONF_PROMPT, default=d.get(CONF_PROMPT, DEFAULT_PROMPT)): str,
        vol.Optional(CONF_TEMP, default=d.get(CONF_TEMP, DEFAULT_TEMP)): vol.All(
            vol.Coerce(int), vol.Range(min=0)
        ),
        vol.Optional(CONF_TIMEOUT, default=d.get(CONF_TIMEOUT, DEFAULT_TIMEOUT)): vol.All(
            vol.Coerce(int), vol.Range(min=1)
        ),
        vol.Optional(
            CONF_DROP_HALLUCINATIONS,
            default=d.get(CONF_DROP_HALLUCINATIONS, DEFAULT_DROP_HALLUCINATIONS),
        ): bool,
    }


class OpenAISTTConfigFlow(ConfigFlow, domain=DOMAIN):
    """Add an STT engine."""

    VERSION = 1

    async def async_step_user(self, user_input: dict[str, Any] | None = None) -> ConfigFlowResult:
        """Server, key, model and a name for the entity."""
        if user_input is not None:
            name = user_input.pop(CONF_NAME)
            await self.async_set_unique_id(f"{user_input[CONF_API_URL]}|{user_input[CONF_MODEL]}")
            self._abort_if_unique_id_configured()
            return self.async_create_entry(title=name, data=user_input)
        schema = vol.Schema(
            {
                vol.Required(CONF_NAME): str,
                vol.Required(CONF_API_URL, default=DEFAULT_API_URL): str,
                vol.Required(CONF_API_KEY): str,
                **_tuning_schema({}),
            }
        )
        return self.async_show_form(step_id="user", data_schema=schema)

    @staticmethod
    @callback
    def async_get_options_flow(config_entry: ConfigEntry) -> OptionsFlow:
        """Edit model, prompt and filters."""
        return OpenAISTTOptionsFlow()


class OpenAISTTOptionsFlow(OptionsFlow):
    """Change an engine's model, prompt, temperature, timeout or filter."""

    async def async_step_init(self, user_input: dict[str, Any] | None = None) -> ConfigFlowResult:
        if user_input is not None:
            return self.async_create_entry(data=user_input)
        current = {**self.config_entry.data, **self.config_entry.options}
        return self.async_show_form(step_id="init", data_schema=vol.Schema(_tuning_schema(current)))
