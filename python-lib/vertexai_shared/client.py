import re


def _aiplatform_module():
    from google.cloud import aiplatform

    return aiplatform


def init_aiplatform(*, project_id: str, location: str, credentials=None) -> None:
    """Initialize Vertex AI SDK exactly as the reference implementation."""

    if credentials is None:
        _aiplatform_module().init(project=project_id, location=location)
    else:
        _aiplatform_module().init(
            project=project_id, location=location, credentials=credentials
        )


def build_endpoint(*, endpoint_id: str, endpoint_type: str):
    endpoint_type = (endpoint_type or "PRIVATE_PSC").strip().upper()
    if endpoint_type == "PRIVATE_PSC":
        return _aiplatform_module().PrivateEndpoint(endpoint_name=endpoint_id)
    return _aiplatform_module().Endpoint(endpoint_name=endpoint_id)


def validate_psc_address(psc_address):
    """Match the SDK's accepted IP/DNS override form; reject URLs and paths."""
    if not isinstance(psc_address, str) or not re.fullmatch(
        r"[a-zA-Z0-9.-]+", psc_address
    ):
        raise ValueError("A PSC endpoint IP address or DNS name is required")


def _predict_psc_with_timeout(
    *, endpoint, instances, psc_address, timeout, session_factory=None, verify=False
):
    """Use the documented PSC REST route with a per-request transport timeout.

    PrivateEndpoint.predict has no timeout argument in SDK 1.165.1. Use public
    auth/REST APIs instead of changing its private session or its serving route.
    Requests' timeout bounds connect/read waits, not total inference duration.
    """
    from google.api_core import exceptions
    from google.auth.credentials import with_scopes_if_required
    from google.auth.transport.requests import AuthorizedSession
    from google.cloud.aiplatform.models import Prediction

    validate_psc_address(psc_address)

    endpoint.wait()
    credentials = with_scopes_if_required(
        endpoint.credentials, scopes=["https://www.googleapis.com/auth/cloud-platform"]
    )
    url = f"https://{psc_address}/v1/{endpoint.resource_name}:predict"
    factory = session_factory or AuthorizedSession
    with factory(credentials) as session:
        # Preserve existing callers' SDK-compatible TLS behavior. GPT-OSS opts
        # into verification and its per-attempt cache-salt session explicitly.
        session.verify = verify
        response = session.post(
            url,
            json={"instances": instances},
            timeout=timeout,
        )
        if response.status_code != 200:
            raise exceptions.from_http_response(response)
        payload = response.json()
    return Prediction(
        predictions=payload.get("predictions"),
        deployed_model_id=payload.get("deployedModelId"),
        metadata=payload.get("metadata"),
        model_resource_name=payload.get("model"),
        model_version_id=payload.get("modelVersionId"),
    )


def predict(
    *,
    endpoint,
    endpoint_type: str,
    instances,
    psc_address=None,
    timeout=None,
    psc_session_factory=None,
    psc_verify=False,
):
    endpoint_type = (endpoint_type or "PRIVATE_PSC").strip().upper()

    if endpoint_type == "PRIVATE_PSC" and timeout is not None:
        return _predict_psc_with_timeout(
            endpoint=endpoint,
            instances=instances,
            psc_address=psc_address,
            timeout=timeout,
            session_factory=psc_session_factory,
            verify=psc_verify,
        )

    kwargs = {"instances": instances}
    if timeout is not None:
        kwargs["timeout"] = timeout

    if endpoint_type == "PRIVATE_PSC":
        return endpoint.predict(endpoint_override=psc_address, **kwargs)
    return endpoint.predict(use_dedicated_endpoint=True, **kwargs)
