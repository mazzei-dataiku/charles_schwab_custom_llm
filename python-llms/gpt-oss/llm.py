"""GPT-OSS 20B/120B text chat through Dedicated or PSC Vertex AI endpoints."""

from dataiku.llm.python import BaseLLM
from vertexai_shared import auth as vertex_auth
from vertexai_shared import client as vertex_client
from vertexai_shared import gpt_oss
from vertexai_shared.streaming import stream_single_chunk


class MyLLM(BaseLLM):
    def __init__(self):
        return

    def set_config(self, config: dict, plugin_config: dict) -> None:
        if not isinstance(plugin_config, dict):
            raise TypeError("Invalid plugin configuration: expected an object")
        for key in ("project_id", "location"):
            value = plugin_config.get(key)
            if not isinstance(value, str) or not value.strip():
                raise TypeError(f"Missing plugin setting: {key}")
        if not isinstance(config, dict):
            raise TypeError("Missing model setting: endpoint_id")
        endpoint_id = config.get("endpoint_id")
        if not isinstance(endpoint_id, str) or not endpoint_id.strip():
            raise TypeError("Missing model setting: endpoint_id")
        # Keep the dropdown key introduced by the UI alignment. Older callers
        # may supply endpoint_type; saved configurations with neither use Dedicated.
        endpoint_type = config.get(
            "endpoint_type_ui", config.get("endpoint_type", "DEDICATED")
        )
        if not isinstance(endpoint_type, str) or endpoint_type.strip().upper() not in {
            "PRIVATE_PSC",
            "DEDICATED",
        }:
            raise TypeError(
                "Invalid model setting: endpoint_type must be one of PRIVATE_PSC or DEDICATED"
            )
        self._endpoint_type = endpoint_type.strip().upper()
        self._psc_address = None
        if self._endpoint_type == "PRIVATE_PSC":
            psc_address = plugin_config.get("psc_address")
            if not psc_address:
                raise TypeError(
                    "Missing plugin setting: psc_address is required for endpoint_type=PRIVATE_PSC"
                )
            try:
                vertex_client.validate_psc_address(psc_address)
            except ValueError:
                raise TypeError(
                    "Invalid plugin setting: psc_address must be a PSC endpoint IP address or DNS name"
                ) from None
            self._psc_address = psc_address
        self._config = gpt_oss.validate_generation_settings(config)

        # SDK/auth exceptions can contain credentials or provider bodies. Raise
        # outside the handler so no original exception context is retained.
        try:
            credentials = vertex_auth.build_credentials(plugin_config)
            vertex_client.init_aiplatform(
                project_id=plugin_config["project_id"],
                location=plugin_config["location"],
                credentials=credentials,
            )
            endpoint = vertex_client.build_endpoint(
                endpoint_id=endpoint_id.strip(), endpoint_type=self._endpoint_type
            )
            dedicated_enabled = (
                endpoint.dedicated_endpoint_enabled
                if self._endpoint_type == "DEDICATED"
                else True
            )
            if self._endpoint_type == "PRIVATE_PSC" and not (
                endpoint.private_service_connect_config.enable_private_service_connect
            ):
                raise ValueError("The selected endpoint must have PSC enabled")
            if (
                self._endpoint_type == "DEDICATED"
                and dedicated_enabled is True
                and self._config["bypassPrefixCache"]
            ):
                endpoint.authorized_session = gpt_oss.build_authorized_session(
                    endpoint.credentials
                )
        except Exception:  # noqa: BLE001 -- SDK/auth errors may contain private data.
            self._endpoint = None
            failure = gpt_oss.GPTOSSError(
                "GPT-OSS setup failed; verify GCP credentials, project, location, endpoint access, "
                "and that the endpoint supports the selected routing type"
            )
        else:
            if dedicated_enabled is not True:
                self._endpoint = None
                raise gpt_oss.GPTOSSError(
                    "GPT-OSS requires dedicated endpoints enabled; select a public Vertex AI "
                    "endpoint with dedicated endpoints enabled and save the model configuration again"
                )
            self._endpoint = endpoint
            return
        raise failure

    def process(self, query, settings, trace):
        instances = gpt_oss.build_chat_instances(query, settings, **self._config)
        route_options = {}
        if self._endpoint_type == "PRIVATE_PSC":
            route_options = {
                "psc_address": self._psc_address,
                "psc_verify": True,
                "psc_session_factory": (
                    gpt_oss.build_authorized_session
                    if self._config["bypassPrefixCache"]
                    else None
                ),
            }
        try:
            response = vertex_client.predict(
                endpoint=self._endpoint,
                endpoint_type=self._endpoint_type,
                instances=instances,
                timeout=60,
                **route_options,
            )
            predictions = response.predictions
        except Exception:  # noqa: BLE001 -- Never propagate provider bodies or reasoning.
            failure = gpt_oss.GPTOSSError(
                "GPT-OSS prediction failed; verify endpoint availability, access, and request limits. "
                "For PSC, also check psc_address, private DNS/network reachability, and TLS certificate trust"
            )
        else:
            return gpt_oss.normalize_response(predictions)
        raise failure

    def process_stream(self, query, settings, trace):
        result = self.process(query, settings, trace)
        yield from stream_single_chunk(
            text=result["text"],
            footer={
                key: result[key]
                for key in ("promptTokens", "completionTokens", "finishReason")
                if key in result
            },
        )
