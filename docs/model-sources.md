# Model sources

Use `models/<org>/<model>/` for each Hugging Face checkpoint. Lowercase both
parts of the repo ID and keep its punctuation. For example,
`google/gemma-4-26B-A4B-it` lives in `models/google/gemma-4-26b-a4b-it/`.
The canonical spelling stays in `huggingface.yaml` for links and serving.

| File | Contents |
| --- | --- |
| `huggingface.yaml` | Canonical repo ID, pinned commit, license, access, weight size, and checkpoint config. Keep `content` as the last block mapping. |
| `armada.yaml` | Output filename, catalog text, sizing, research, launch evidence, and reviewed parser or license decisions. `v1Notes` and `v1Format` preserve output comments and formatting. |
| `vllm/<release>.yaml` | Recipe repository, version, commit, path, SHA-256, optional variant, and serving settings. |

`models/v1/` holds the generated Bridge files and is the directory read by
Bridge and `scripts/export_catalog.py`. `armada.yaml` sets `catalog_filename`
to the exact v1 basename, including `.yaml`. Keep existing names such as
`openai-gpt-oss-120B.yaml` and `qwen3-5-0-8b.yaml`. For new entries,
`tools/add_model` lowercases the full ID, replaces `/` with `--`, and appends
`.yaml`. For example, `google/gemma-4-26B-A4B-it` would get
`google--gemma-4-26b-a4b-it.yaml` if it were new. Filenames must be unique
regardless of case.

`models/knowledge/` holds shared parser and architecture evidence. `v1` and
`knowledge` are reserved namespaces. Hugging Face's API returned user accounts
for both names. If a model from either namespace needs a catalog entry,
move the shared knowledge to a top-level `knowledge/` directory and update the
builder and intake together. For the `v1` namespace, also resolve the collision
with the generated output path and its readers before adding entries there.

## Model provider and logo

`models/knowledge/organizations.yaml` maps Hugging Face organizations to a
Bridge display name (`modelProvider`) and logo. The map stores the company
name in `company` and requires a `companySource` URL when the names differ.
The company fields are source metadata. Bridge v1 uses the display name.
Organization IDs match regardless of case. The logo
pins use the Hugging Face organization overview API's `avatarUrl` values,
which point to specific image uploads and match the URLs Bridge v1 accepts.
When an organization is missing, add its display name, company, and verified
logo URL to that file. Build and intake report the missing organization by name.

The build and intake use the organization in the model card's `base_model`
lineage for derivatives. An explicit `base_model` in `armada.yaml` selects a
reviewed base checkpoint. Intake records the checkpoint's own publisher as
`checkpointPublisher` in `huggingface.yaml` and uses the base model's company
in its attribution message. The FP8 checkpoint `RedHatAI/gemma-4-31B-it-FP8-block`
uses Google's provider and logo and records Red Hat AI as the checkpoint publisher.

Set `catalog.modelProvider` or `catalog.logoUrl` in `armada.yaml` to override
either field. An empty logo hides it in the v1 output. Intake pre-fills both
fields when it finds one provider. Remove the pre-filled fields before
approval to let future builds follow map updates. If a card names base
models from several organizations, review the lineage and select a base or
set both overrides before building.

## Runtimes

Keep runtime-specific files inside the checkpoint folder. `vllm/` holds
vLLM recipe pins. A later PR will add `sglang/` and `nim/`.

## Add a checkpoint

Run `tools/add_model org/model` for a public Hugging Face checkpoint. The
command creates a pinned `huggingface.yaml` and an `armada.yaml` draft. Supply
`--recipe-path` to pin an upstream recipe for `v0.34.0`. The command takes
the catalog location from the checkout containing the script.

Intake reads architecture classes and `model_type` from `config.json`. It
checks the pinned chat template for tool-call and reasoning markers and
records the tokenizer format. The signature includes any `base_model` IDs
from the Hugging Face card. When the card identifies one cataloged parent,
`base_model` links to its canonical Hugging Face ID. With missing or multiple
parents, `baseModelReview` records what intake found for review.

Parser suggestions are ranked in this order.

1. A field verified in a launch of the exact checkpoint revision or its
   base checkpoint.
2. A matching chat-template signature, including tokenizer format and
   model type where recorded.
3. A pinned vLLM recipe for the model or architecture.
4. A class-only knowledge row, marked `class only`.

`parserSuggestions` records the deciding signal for each suggestion.
`research.parserConflicts` records disagreeing signals, including a mismatch
with a required tokenizer format. Review conflicts and any required template
override before enabling a parser. An inherited value carries its architecture
and untested status. `research.siblingLaunches`
records launch evidence with the checkpoint and date, including related
models with a matching template. Intake uses the new checkpoint's config
for its own layer types and KV parameters when available.

Fill out the catalog fields and review the serving settings and suggestions
before setting `status: ready`. The build uses the pinned recipe's parser
defaults and reviewed `research.parserOverrides`. It uses the checkpoint
context unless the serving settings explicitly select a recipe context value.

When any declared architecture is absent from knowledge, or the checkpoint
declares no architecture, intake writes `research_required: true` and
`new architecture, needs research`. Coverage lists the entry and the build
refuses it. Research the architecture, add or update the evidence, and clear
the gate after review.

## Build and coverage

Run `tools/build` to generate Bridge v1 for `v0.34.0`. Commit the source files
with any generated changes. `tools/build --check` checks the tracked outputs
for changes, missing files, or stale files. These commands use the dependencies
in `scripts/requirements.txt`.

Run the tests with
`uv run --isolated -q --python 3.12 --with-requirements scripts/requirements.txt --with tzdata==2026.6 python -m pytest scripts/tests -q`.
PyArrow needs `tzdata` where the system has no time zone database.

Run `tools/build --release v0.34.0 --coverage` to list configured, unsupported,
missing, and research-required checkpoints. Set `targeted_releases` in
`armada.yaml` to declare release intent. Coverage exits nonzero if a targeted
release file is missing. Record a known incompatibility in
`vllm/<release>.yaml` with `unsupported: true` and a nonempty `reason`.

## Provenance

Run `tools/build --provenance` to write a source map beside each built
checkpoint at `provenance/v0.34.0.yaml`. `tools/build --check --provenance`
checks the maps. Git ignores them. The builder fetches pinned recipes from
GitHub, checks their SHA-256, and caches the verified bytes in
`.cache/vllm-recipes/`. A populated cache supports offline builds. If checking
a cached recipe fails, remove that cached file and rebuild to fetch it again.

## Example CODEOWNERS paths

```text
/models/*/*/huggingface.yaml
/models/*/*/armada.yaml
/models/*/*/vllm/*.yaml
/models/knowledge/*.yaml
```
