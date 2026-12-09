# Model sources

Edit the inputs under `models/sources/`, run `tools/build`, and commit the inputs
with any generated changes in `models/v1/`. Run `tools/build --check` to catch
byte changes and missing or stale output. Both commands use the dependencies in
`scripts/requirements.txt`. When removing a model, remove its generated file too.

Run the tests with
`uv run --isolated -q --python 3.12 --with-requirements scripts/requirements.txt --with tzdata==2026.6 python -m pytest scripts/tests -q`.
PyArrow needs `tzdata` where the system has no time zone database.

| Input | Contents |
| --- | --- |
| `huggingface/<checkpoint>.yaml` | Hub ID and commit, license, access, checkpoint size and the pinned `config.json` under `content`. |
| `armada/<entry>.yaml` | Checkpoint reference, catalog text, tags, sizing, tracking, research, and any reviewed parser or license decisions. `v1Notes` becomes the evidence comments and `v1Format` preserves the recipe copy date and formatting. |
| `vllm/v0.34.0/<entry>.yaml` | Recipe repository, version, commit, path, and SHA-256, plus the selected variant and serving settings. |

The builder derives parser defaults from the selected recipe and context from the
checkpoint config. Armada can override parser defaults. The vLLM source can select
the recipe context length or its base `--max-model-len` flag. Keep `content` as the
last block mapping in each Hugging Face file.

The builder fetches raw recipes from GitHub at the pinned commit and verifies each
file's SHA-256. It stores verified bytes in `.cache/vllm-recipes/` under their
hashes. Builds can run offline once the required recipes are cached. If a cached
file fails verification, remove it and rerun the build to fetch a fresh copy.
The builder embeds the config and recipe blocks in v1 with their formatting and
comments intact. The catalog and snapshot exporter read the generated v1 files.
