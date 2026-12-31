# Packaging and customer deployment

[Project README](../README.md) · [Installation and authentication](setup.md)

Use one reviewed **1.3.1** plugin revision for DSS 14 and DSS 15. Record the commit
and environment-specific results. See the [release validation record](COMPATIBILITY.md#v131-release-validation)
for user-reported live evidence and the [target-runtime checklist](COMPATIBILITY.md#live-dss-validation-requirements)
for deployments not yet covered.

## Prepare an identifiable artifact

The plugin is Python-based; this repository defines no separate compilation
step. Put plugin contents at the ZIP root, including:

```text
plugin.json
python-llms/
python-lib/
code-env/
```

For a reviewed, committed revision, the following example creates an archive
containing those runtime paths without local development artifacts. Replace
`REVIEWED_COMMIT` with the approved commit hash and use it in the filename:

```bash
git archive --format=zip --output=/tmp/charles-schwab-custom-llm-REVIEWED_COMMIT.zip REVIEWED_COMMIT plugin.json python-llms python-lib code-env
unzip -l /tmp/charles-schwab-custom-llm-REVIEWED_COMMIT.zip
```

This exports committed content only; it excludes pending working-tree changes.
Inspect the ZIP before distribution, including any additional runtime assets
referenced by descriptors if such assets are added later. These commands are
documentation examples and were not executed during this cleanup.

Do not package the whole working directory with a blanket ZIP command. Keep
private handoffs, instruction files, credentials, `.aws`, `.git`, `.codex`, local
environments, logs, caches and coverage outputs out of customer artifacts.
`.gitignore` does not remove an already tracked file or control an arbitrary ZIP
tool. Run the applicable dependency/security checks in the environment where they
are configured; a historical hook run is not current security evidence.

## Install and verify

1. Install/update using the approved DSS plugin-administration workflow. Build
   or update the plugin code environment and record its resolved packages.
2. Save model configuration and verify DSS loads the intended plugin revision.
   Use separate chat and text-embedding entry IDs/capabilities; entries may share
   a connection. Verify credentials are available to the DSS worker, not just
   the developer shell.
3. Run a basic completion and a single embedding before a disposable
   ingestion/search workflow. Keep the plugin environment separate from the
   Knowledge Bank retrieval environment.
4. Confirm Gemma's actual vector-serving contract and required network/IAM/TLS
   configuration. A successful managed Gemini embedding is not evidence for
   deployed Gemma endpoint behavior.
5. Follow the [live validation checklist](COMPATIBILITY.md#live-dss-validation-requirements)
   and record outcomes on each intended DSS version before production approval.

Reload/restart workers only through the supported target-environment process
with operational authorization. No universal verified worker-restart command is
provided by this repository. Use disposable test assets and preserve previously
successful Knowledge Banks; see the [historical smoke-test guidance](embedding-validation-history.md).
