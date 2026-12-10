# Model sources

Use `models/<org>/<model>/` for each Hugging Face checkpoint. Lowercase both
parts of the repo ID and keep its punctuation. For example,
`google/gemma-4-26B-A4B-it` lives in `models/google/gemma-4-26b-a4b-it/`.
The canonical spelling stays in `huggingface.yaml` for links and serving.

| File | Contents |
| --- | --- |
| `huggingface.yaml` | Canonical repo ID, pinned commit, license, access, source IDs, weight size, and checkpoint config. |
| `armada.yaml` | Output filename, catalog text, sizing, research, launch evidence, and reviewed parser or license decisions. `v1Notes` and `v1Format` preserve output comments and formatting. |
| `vllm/<YYYY-MM-DD>.yaml` | vLLM recipe retrieval date, source pin, upstream version metadata, serving settings, and launch evidence. |
| `sglang/<YYYY-MM-DD>.yaml` | Cookbook and command-source pins, parser choices, and example serving flags. |
| `nim/<tag>.yaml` | NGC image and tag, metadata pin, and profiles with backend, precision, tensor parallelism, and GPU. |

Keep `content` as the last block mapping in `huggingface.yaml`.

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

Keep runtime files in the checkpoint folder. Each file holds one snapshot.
The vLLM filename is the UTC date the recipe was retrieved.
`snapshot_date` repeats that date inside the YAML. Set the active filename
stem in `armada.yaml` and quote it.

```yaml
runtimes:
  vllm:
    active: '2026-12-07'
  sglang:
    active: '2026-12-09'
  nim:
    active: '2.1.7'
```

The builder reads only the active pin for each runtime and fails if the
corresponding file is missing. Keep newer pins alongside the active file
when the source bytes change. `source` has the same keys for every runtime.

```yaml
source:
  repo: vllm-project/vllm
  commit: 6886c6a90947e96cc31fcfd68ad7c9e03e534612
  upstream_commit_date: '2026-12-09'
  retrieved: '2026-12-10'
```

Quote dates in YAML. `upstream_commit_date` records the upstream commit's
calendar date. For a registry image, `repo` is the registry path, `commit`
is the image digest or release tag, and `upstream_commit_date` is the
published date when available, otherwise `null`. The file also pins the
recipe path and its SHA-256.

`upstream` copies the recipe's version floors, optional nightly requirement,
image references, install overrides, hardware status, and serve flags under
their original field names.
The schema has no maximum tested version. Keep `launched_on` empty until a
real launch. A launch entry needs a `source` pointing to the log or test
record. Add the launch date and version, commit, or image used. Include any
observed serving settings in `settings`. Stable builds and nightlies can
both be recorded. A copied upstream image is recipe guidance by itself.

`recommendations` exposes the pinned recipe's parsers, context length, and
flags to offline coverage. `recipeContextLength` cites the vLLM recipe.
`maxPositionEmbeddings` cites the pinned checkpoint config when it
specifies a text position limit. Each key has a citation in
`recommendation_sources`. Build verifies the values and citations against
the active recipe and the checkpoint config.

`huggingface.yaml` keeps source IDs in `ids`. Set `ids.huggingface` to the
canonical `repo` value, including case. When there is a NIM, set
`ids.ngc_nim` to its NGC path in `org/team/name` form, without a registry
hostname or tag. Gemma 4 26B uses these IDs.

```yaml
ids:
  huggingface: google/gemma-4-26B-A4B-it
  ngc_nim: nim/google/gemma-4-26b-a4b-it
```

- `sglang/` pins the cookbook page and its command source at the same
  `sgl-project/sglang` commit, with a SHA-256 for each raw file. An inline
  command uses the cookbook page for both pins. `2026-12-09.yaml` names the
  snapshot by its retrieval date. The serving choices include the command and
  parser settings from the guide.

- `nim/` uses the NGC image tag as the filename and stores the SHA-256 of
  the tagged metadata response. Profiles record the precision, tensor
  parallelism, and GPU when the response names one. Each profile's
  `inferenceBackend` comes from NGC's `inference_backend` field. A null
  value means the field is absent from the response. For the shared
  experimental Mistral Large 4 image, `sharedExperimental` marks the image
  and the pin checks NGC's tag metadata. `profileSourceUrl` links to the
  NVIDIA support matrix for its profiles. The tag response has no profiles,
  so their backend values are null.

Record an upstream serving choice as `from <source>, not tested` until
there is launch evidence for that choice. A matching pin verifies the source
bytes. Launch evidence requires a separate test.

## Add a checkpoint

Run `tools/add_model org/model` for a public Hugging Face checkpoint. The
command creates a pinned `huggingface.yaml` with `ids.huggingface` and an
`armada.yaml` draft. Supply `--recipe-path` to pin the current vLLM main
recipe by retrieval date and set its active pointer. The command takes the
catalog location from the checkout containing the script.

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

Run `tools/build` to generate Bridge v1 and per-model source maps.
Commit source files with any generated v1 changes. `tools/build --check`
checks the tracked outputs for changes, missing files, or stale files.
It also warns if a runtime source was retrieved more than
`SOURCE_MAX_AGE_DAYS` days ago. The default in `scripts/build_models.py`
is 30 days. These commands use `scripts/requirements.txt`.

Both commands validate the active runtime files and compare pins against raw upstream
bytes or cached copies. The builder allows `raw.githubusercontent.com` for the
vLLM and SGLang repositories and `api.ngc.nvidia.com` for NIM. Fetches reject
redirects. Offline builds use the cached bytes in `.cache/vllm-recipes/`,
`.cache/sglang-sources/`, and `.cache/nim-metadata/`. If an NGC tag starts
returning different bytes, review the metadata before updating its SHA-256.

Run the tests with
`uv run --isolated -q --python 3.12 --with-requirements scripts/requirements.txt --with tzdata==2026.6 python -m pytest scripts/tests -q`.
PyArrow needs `tzdata` where the system has no time zone database.

Run `tools/build --coverage` to list configured, unsupported, missing,
and research-required checkpoints. It works offline. The runtime table
flags inactive SGLang and NIM pins. Coverage lists newer inactive vLLM
pins and changes in the newest pin's version floors, nightly requirements,
Docker images, hardware status, and serve flags. Use
`--snapshot YYYY-MM-DD` with coverage to inspect entries on one date.
`tools/build --release v0.34.0 --coverage` is an alias for active coverage.
Use `targeted_snapshots` to declare dates expected in date-filtered coverage.
Coverage exits nonzero if a targeted snapshot is missing.
For a known incompatibility, put `unsupported: true` and a nonempty
`reason` in the date-named file.

## Provenance

Every build writes a source map beside each built checkpoint at
`provenance/<YYYY-MM-DD>.yaml`. `tools/build --check --provenance`
also checks the maps. Git ignores them.

The maps and coverage list serving evidence with the source file and its
dates. They rank checked launch evidence, template markers, recipe guidance,
and model class in that order. A newer upstream date breaks ties within
the same rank. Retrieval dates break remaining date ties. Coverage shows
each disagreeing candidate. The source map also lists the inputs used in
Bridge v1, including the pinned checkpoint or recipe for context, the
catalog resource requirements, and any reviewed parser overrides.

The builder fetches pinned recipes from
GitHub, checks their SHA-256, and caches the verified bytes in
`.cache/vllm-recipes/`. A populated cache supports offline builds. If checking
a cached recipe fails, remove that cached file and rebuild to fetch it again.

## Example CODEOWNERS paths

```text
/models/*/*/huggingface.yaml
/models/*/*/armada.yaml
/models/*/*/vllm/*.yaml
/models/*/*/sglang/*.yaml
/models/*/*/nim/*.yaml
/models/knowledge/*.yaml
```
