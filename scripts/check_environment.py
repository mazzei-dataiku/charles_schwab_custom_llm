"""Offline validation of interpreter declarations and real SDK API contracts."""

import inspect
import json
import sys
from importlib import metadata
from pathlib import Path

from google.api_core import exceptions
from google.auth.transport.requests import AuthorizedSession, Request
from google.cloud import aiplatform
from google.cloud.aiplatform_v1.types import GenerationConfig
from google.oauth2 import service_account
from requests import exceptions as requests_exceptions
from requests_toolbelt.adapters.socket_options import TCPKeepAliveAdapter


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    descriptor = json.loads((root / "code-env/python/desc.json").read_text())
    interpreter = f"PYTHON{sys.version_info.major}{sys.version_info.minor}"
    if interpreter not in descriptor["acceptedPythonInterpreters"]:
        raise SystemExit(f"{interpreter} is not accepted by the existing descriptor")

    contracts = [
        (aiplatform.init, {"project", "location", "credentials"}),
        (aiplatform.Endpoint, {"endpoint_name"}),
        (aiplatform.PrivateEndpoint, {"endpoint_name"}),
        (
            aiplatform.Endpoint.predict,
            {"instances", "use_dedicated_endpoint", "timeout"},
        ),
        (
            aiplatform.PrivateEndpoint.predict,
            {"instances", "endpoint_override"},
        ),
        # Timed PSC prediction uses the public auth/REST transport, since the
        # installed SDK's high-level PrivateEndpoint.predict has no timeout.
        (AuthorizedSession.request, {"timeout"}),
    ]
    mismatches = []
    for function, required in contracts:
        missing = required - inspect.signature(function).parameters.keys()
        if missing:
            mismatches.append(f"{function.__qualname__}: missing {sorted(missing)}")

    # Import-time smoke checks only; no credentials or network calls.
    assert callable(Request)
    assert callable(TCPKeepAliveAdapter)
    assert callable(service_account.Credentials.from_service_account_info)
    assert "top_p" in GenerationConfig.meta.fields
    for top_p in (0.0, 0.95, 1.0):
        assert (
            json.loads(GenerationConfig.to_json(GenerationConfig(top_p=top_p)))["topP"]
            == top_p
        )
    assert issubclass(exceptions.DeadlineExceeded, exceptions.GoogleAPIError)
    assert issubclass(requests_exceptions.Timeout, requests_exceptions.RequestException)
    sys.path.insert(0, str(root / "python-lib"))
    from vertexai_shared import auth, client, embeddings, gemini

    assert all((auth, client, embeddings, gemini))
    print(f"Python {sys.version.split()[0]}: accepted by unchanged Dataiku descriptor")
    print("Real Google/Requests SDK imports: PASS (offline)")
    for package in (
        "google-cloud-aiplatform",
        "google-auth",
        "google-api-core",
        "anyio",
        "requests",
        "urllib3",
    ):
        print(f"{package}=={metadata.version(package)}")
    print(
        "Customer-runtime parity: UNVERIFIED (customer plugin Python/version set unknown)"
    )
    if mismatches:
        for mismatch in mismatches:
            print(f"SDK API contract: FAIL: {mismatch}")
        raise SystemExit(1)
    print("SDK endpoint API contracts: PASS")
    print("SDK Gemini top_p -> topP serialization, including zero: PASS")


if __name__ == "__main__":
    main()
