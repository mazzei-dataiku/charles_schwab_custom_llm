# Installation and authentication

[Project README](../README.md)

These steps apply to plugin **1.3.1**. Successful live DSS validation has been
reported by the user; see the [release evidence and scope](COMPATIBILITY.md#v131-release-validation).
Follow the [compatibility checklist](COMPATIBILITY.md#live-dss-validation-requirements)
for additional target deployments. For local Python setup, see the
[development guide](development.md).

## Requirements

### Dataiku

- Dataiku DSS with Python LLM plugin support
- LLM Mesh enabled and configured
- Appropriate permissions to install and configure plugins

A previous revision was reported to work with Cobuild on **Dataiku DSS 14.7.3**.
That historical test is separate from the current user-reported release validation;
a complete DSS 14/15 matrix is not established by either report.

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

For GPT-OSS, select Dedicated or Private Service Connect (PSC) and enter the
deployed Vertex Endpoint ID. Credentials must be able to read endpoint metadata
and invoke predictions. PSC also requires the existing plugin-level `psc_address`,
private network/DNS reachability, project allowlisting, and trusted TLS certificates
matching the address. Configurations without an endpoint type retain Dedicated
routing. Live GPT-OSS PSC deployment validation is outstanding; see the
[PSC prerequisites and manual procedure](gpt-oss.md#psc-configuration-and-prerequisites).
Defaults are 1024 output tokens, temperature
0.0, low reasoning effort, and enabled **Bypass prefix cache reuse**. Existing
connections inherit the new defaults when fields are absent; explicit false for
cache bypass is retained. See [GPT-OSS configuration](gpt-oss.md).

Embedding dimensions default to `0` (native output). Gemini embedding location
inherits the plugin region unless an explicit override is saved; blank and null
also inherit. A regional override is necessary if the plugin location is `global`.
Gemma embeddings use the plugin region. See [embedding guidance](embeddings.md).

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
