import math
import re

from google.api_core import exceptions as google_exceptions
from requests import exceptions as requests_exceptions

from vertexai_shared import client as vertex_client
from vertexai_shared import gemini as vertex_gemini

DEFAULT_TIMEOUT_SECONDS = 60
DEFAULT_GEMINI_EMBEDDING_MODEL_ID = "text-embedding-005"
GEMINI_TASK_TYPES = {
    "RETRIEVAL_QUERY",
    "RETRIEVAL_DOCUMENT",
    "SEMANTIC_SIMILARITY",
    "CLASSIFICATION",
    "CLUSTERING",
    "QUESTION_ANSWERING",
    "FACT_VERIFICATION",
    "CODE_RETRIEVAL_QUERY",
}
_DOCUMENT_PURPOSES = {"document", "documents", "retrieval_document"}
_LOCATION_RE = re.compile(r"^[a-z]+(?:-[a-z]+)+[0-9]$")


def get_text(query) -> str:
    text = query.get("text") if isinstance(query, dict) else None
    if not isinstance(text, str) or not text:
        raise ValueError("Embedding query must contain a non-empty text string")
    return text


def is_document_request(query, settings) -> bool:
    """Accept document hints at the top level or in settings.context."""
    context = settings.get("context") if isinstance(settings, dict) else None
    for source in (settings, context, query):
        if not isinstance(source, dict):
            continue
        for key in ("purpose", "inputType", "input_type", "type"):
            value = source.get(key)
            if isinstance(value, str) and value.strip().lower() in _DOCUMENT_PURPOSES:
                return True
    return False


def validate_timeout(value) -> float:
    if value is None:
        return float(DEFAULT_TIMEOUT_SECONDS)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(
            "Invalid embedding setting: embedding_timeout_seconds must be a finite positive number"
        )
    if not math.isfinite(value) or value <= 0:
        raise TypeError(
            "Invalid embedding setting: embedding_timeout_seconds must be a finite positive number"
        )
    return float(value)


def validate_embedding_location(value, *, setting_name="embedding_location") -> str:
    if not isinstance(value, str) or not value.strip():
        raise TypeError(f"Invalid embedding setting: {setting_name} must be a non-empty regional Vertex AI location")
    location = value.strip()
    if location.lower() == "global":
        raise TypeError(
            f"Invalid embedding setting: {setting_name}=global is not supported for this Vertex embedding backend; configure a regional Vertex AI location such as us-central1"
        )
    if not _LOCATION_RE.match(location):
        raise TypeError(
            f"Invalid embedding setting: {setting_name} must be a regional Vertex AI location such as us-central1"
        )
    return location


def validate_dimensions(value, *, required: bool = False):
    if isinstance(value, bool):
        raise TypeError("Invalid embedding setting: embedding_dimensions must be a non-negative integer; 0 uses the model default")
    if value is None or (isinstance(value, str) and not value.strip()) or (isinstance(value, int) and value == 0):
        if required:
            raise TypeError("Missing embedding setting: embedding_dimensions")
        return None
    if not isinstance(value, int) or value < 0:
        raise TypeError("Invalid embedding setting: embedding_dimensions must be a non-negative integer; 0 uses the model default")
    return int(value)


def validate_vector(vector, *, expected_dimensions=None):
    if not isinstance(vector, list) or not vector:
        raise ValueError("Embedding response did not contain a non-empty vector")
    out = []
    for index, value in enumerate(vector):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"Embedding response vector value at index {index} is not a finite number")
        out.append(float(value))
    if expected_dimensions is not None and len(out) != expected_dimensions:
        raise ValueError(
            f"Embedding response vector has {len(out)} dimensions; expected {expected_dimensions}"
        )
    return out


def _public_model_resource(*, project_id: str, location: str, model_id: str) -> str:
    return (
        f"projects/{project_id}/locations/{location}"
        f"/publishers/google/models/{model_id}"
    )


def _parse_gemini_embedding(response: dict, *, expected_dimensions=None):
    predictions = response.get("predictions") if isinstance(response, dict) else None
    if not isinstance(predictions, list) or not predictions:
        raise ValueError("Vertex embedding response did not contain predictions")
    first = predictions[0]
    if not isinstance(first, dict):
        raise ValueError("Vertex embedding prediction must be an object")
    embeddings = first.get("embeddings")
    if isinstance(embeddings, dict):
        values = embeddings.get("values")
        statistics = embeddings.get("statistics") if isinstance(embeddings.get("statistics"), dict) else {}
    else:
        values = first.get("values")
        statistics = first.get("statistics") if isinstance(first.get("statistics"), dict) else {}
    vector = validate_vector(values, expected_dimensions=expected_dimensions)
    usage = {}
    token_count = statistics.get("token_count")
    if isinstance(token_count, int) and token_count >= 0:
        usage["promptTokens"] = token_count
    return vector, usage


def invoke_gemini_embedding(
    *,
    project_id: str,
    location: str,
    model_id: str,
    bearer_token: str,
    text: str,
    task_type: str,
    output_dimensionality=None,
    timeout_seconds=DEFAULT_TIMEOUT_SECONDS,
):
    output_dimensionality = validate_dimensions(output_dimensionality)
    url = (
        f"https://{location}-aiplatform.googleapis.com/v1/"
        f"{_public_model_resource(project_id=project_id, location=location, model_id=model_id)}:predict"
    )
    instance = {"content": text, "task_type": task_type}
    payload = {"instances": [instance], "parameters": {"autoTruncate": True}}
    if output_dimensionality is not None:
        payload["parameters"]["outputDimensionality"] = output_dimensionality
    try:
        response = vertex_gemini.invoke_json(
            url=url,
            bearer_token=bearer_token,
            payload=payload,
            timeout=timeout_seconds,
        )
    except requests_exceptions.Timeout as exc:
        raise TimeoutError("Vertex embedding request timed out") from exc
    except requests_exceptions.RequestException as exc:
        raise ConnectionError(f"Vertex embedding request failed: {exc}") from exc
    return _parse_gemini_embedding(response, expected_dimensions=output_dimensionality)


def build_gemma_embedding_instance(text: str, *, is_document: bool):
    return {"content": text, "input_type": "document" if is_document else "query"}


def parse_gemma_embedding_prediction(predictions, *, expected_dimensions=None):
    if isinstance(predictions, dict):
        prediction_list = [predictions]
    else:
        prediction_list = predictions
    if not isinstance(prediction_list, list) or not prediction_list:
        raise ValueError("Gemma embedding response did not contain predictions")
    first = prediction_list[0]
    if isinstance(first, dict):
        for key in ("embedding", "embeddings", "values"):
            value = first.get(key)
            if isinstance(value, list):
                return validate_vector(value, expected_dimensions=expected_dimensions), {}
            if isinstance(value, dict) and isinstance(value.get("values"), list):
                return validate_vector(value["values"], expected_dimensions=expected_dimensions), {}
    if isinstance(first, list):
        return validate_vector(first, expected_dimensions=expected_dimensions), {}
    raise ValueError("Gemma embedding response did not contain a supported vector field")


def invoke_gemma_embedding(
    *,
    endpoint,
    endpoint_type: str,
    psc_address,
    text: str,
    is_document: bool,
    expected_dimensions=None,
    timeout_seconds=DEFAULT_TIMEOUT_SECONDS,
):
    instances = [build_gemma_embedding_instance(text, is_document=is_document)]
    try:
        response = vertex_client.predict(
            endpoint=endpoint,
            endpoint_type=endpoint_type,
            instances=instances,
            psc_address=psc_address,
            timeout=timeout_seconds,
        )
    except (TimeoutError, requests_exceptions.Timeout, google_exceptions.DeadlineExceeded) as exc:
        raise TimeoutError("Vertex Gemma embedding request timed out") from exc
    except (google_exceptions.GoogleAPIError, requests_exceptions.RequestException) as exc:
        raise ConnectionError(f"Vertex Gemma embedding request failed: {exc}") from exc
    return parse_gemma_embedding_prediction(
        response.predictions,
        expected_dimensions=expected_dimensions,
    )
