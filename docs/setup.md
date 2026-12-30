# Installation and authentication

[Project README](../README.md)

These steps describe setup requirements. Live DSS 14 and DSS 15 validation
remains pending; follow the [compatibility checklist](COMPATIBILITY.md#live-dss-validation-requirements)
before customer deployment. For local Python setup, see the
[development guide](development.md).

## Requirements

### Dataiku

- Dataiku DSS with Python LLM plugin support
- LLM Mesh enabled and configured
- Appropriate permissions to install and configure plugins

A previous revision was reported to work with Cobuild on **Dataiku DSS 14.7.3**.
The current shared implementation still requires live validation on both DSS versions.

### Google Cloud

- Google Cloud project
- Vertex AI API enabled
- Access to the intended Vertex AI model
- Appropriate IAM permissions for model inference
- Network connectivity between Dataiku DSS and Vertex AI

### Python

The plugin requires a compatible Python code environment with the dependencies used by its authentication and Vertex AI integration modules.

Refer to the plugin's code environment configuration for the exact Python version and dependency requirements.

## Installation

1. Install the plugin into Dataiku DSS using the plugin management interface or your established plugin deployment process.
2. Configure or update the plugin's Python code environment.
3. Verify the required Python dependencies are installed.
4. Configure Google Cloud authentication.
5. Create and configure an LLM connection using the plugin's model implementation.
6. Select the desired Vertex AI model and configure its supported parameters.
7. Test a basic completion request before enabling advanced workflows.

Configuration options depend on the model implementation.

Use separate DSS model entries with unique IDs for `Chat completion` and
`Text embedding`; these entries can share a connection. The entry ID identifies
the saved DSS model configuration, not the Google publisher model or Vertex
endpoint. Recheck the saved capability and recipe/Knowledge Bank selection
after editing an entry. See [deployment](deployment.md) for packaging and
installation verification.

## Authentication

The plugin uses shared authentication functionality located in:

`python-lib/vertexai_shared/auth.py`

Authentication must provide valid Google Cloud credentials with permission to invoke the configured Vertex AI endpoint.

Use the authentication method appropriate for the deployment environment and security requirements.

**Security recommendations:**

- Prefer managed credentials or workload identity where available.
- Avoid embedding service account keys directly in source code.
- Do not commit credentials, access tokens, or private keys.
- Apply least-privilege IAM permissions.
- Keep sensitive information out of application logs.
