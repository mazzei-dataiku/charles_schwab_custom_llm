# Historical embedding and Knowledge Bank evidence

[Project README](../README.md) · [Embedding configuration](embeddings.md)

## Evidence and scope

This records an earlier developer-reported DSS **15.3** Gemini-connector smoke
test preserved in the private development handoff. The earlier conversation
described a successful recipe build and a Knowledge Bank Search screenshot.
The original job logs and screenshots are not included in this repository, and
this documentation review did not repeat the test or independently verify them.

The plugin has since changed. This historical result does not validate the
current revision on DSS 14 or DSS 15, Gemma embeddings, correct provider task
selection, or customer-runtime parity. Current local results and required live
checks remain in [COMPATIBILITY.md](COMPATIBILITY.md).

## Reported successful workflow

The developer used a churn-example dataset with an `embedding_text` summary
column, then ran an Embed Dataset recipe into a ChromaDB Knowledge Bank.

| Setting or observation | Historical report |
| --- | --- |
| DSS runtime | 15.3 |
| Connector | Gemini Flash connector, using its separate text-embedding model entry |
| Source text | `embedding_text`, a plain-text summary of each row |
| Splitting / update mode | Do not split / Overwrite |
| Vector store | ChromaDB; UI displayed the default Euclidean similarity metric |
| Build result | Successful, with **1,809 chunks** |
| Search result | Relevant example rows and their metadata returned |

The example search described a customer in a particular state with low churn
risk and a specified amount of daytime usage. Search returned similar rows and
metadata. This is evidence reported for semantic retrieval, not exact numeric
filtering, retrieval quality, throughput, or query/document task correctness.

Selected source columns were retained as metadata alongside the summaries. A
phone field was metadata, not embedded text. For customer datasets, select an
approved row identifier and metadata fields; do not copy private row contents
into diagnostic logs or test documentation. Private project, dataset, model-entry
and instance identifiers are intentionally omitted here.

## Configuration lesson

An earlier attempt reported `Text not supported`. The developer then assigned a
distinct DSS model-entry ID for text embeddings, checked its `Text embedding`
capability, reselected it in the recipe/Knowledge Bank, and reported success.
This sequence suggests checking capability and saved references first; it does
not prove a duplicate-ID defect in DSS or a problem with the source text.

Use separate, uniquely identified chat and text-embedding entries, which can
share a connection. A DSS entry ID identifies a configured Mesh model; it is
different from the Google publisher model ID or Vertex endpoint ID.

The historical RAG recipe log mentioned an internal Python 3.9 environment.
That environment was separate from the plugin code environment. It does not
justify changing the plugin's accepted Python interpreters or dependencies.

## Repeat validation safely

1. Record the reviewed plugin commit, DSS patch version, actual plugin code
   environment, entry ID/capability, provider model, region and vector dimensions.
2. Use a small disposable dataset and Knowledge Bank. Confirm one text produces
   a finite vector before starting a larger ingestion job.
3. Select the dedicated text-embedding entry, build the disposable Knowledge
   Bank, and use its Search tab with a distinctive known row and a paraphrase.
4. Check returned text and approved metadata. Separately verify provider
   document/query task selection using sanitized request-shape information.
5. Repeat for both DSS versions and each required backend/routing mode. A
   successful Gemini test does not establish Gemma endpoint compatibility.

Preserve any existing successful Knowledge Bank; do not overwrite it merely to
repeat a smoke test. A model, task or dimension change may require rebuilding a
disposable index rather than mixing incompatible vector spaces. Use the
Knowledge Bank's appropriate retrieval environment separately from the plugin
environment, and authorize live calls before execution because they may incur
inference charges or modify DSS assets.
