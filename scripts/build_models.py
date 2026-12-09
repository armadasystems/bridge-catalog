#!/usr/bin/env python3
"""Build the Bridge v1 model files from three sources."""

import argparse
from hashlib import sha256
from http.client import HTTPException
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from textwrap import indent
from urllib.request import HTTPRedirectHandler, build_opener

import yaml

ROOT = Path(__file__).resolve().parents[1]
VLLM_VERSION = "v0.34.0"
VLLM_REPO = "vllm-project/vllm"
RECIPE_CACHE = Path(".cache/vllm-recipes")
CATALOG_FIELDS = (
    "name", "description", "type", "version", "tags", "logoUrl", "modelProvider",
)
PARSER_FLAGS = {
    "--tool-call-parser": "toolCallParser",
    "--reasoning-parser": "reasoningParser",
}


class Quoted(str):
    """A string rendered with the v1 catalog's double quotes."""


class InlineList(list):
    """A list rendered on one line, as in the v1 catalog."""


class CatalogDumper(yaml.SafeDumper):
    """Preserve the catalog's ordering and formatting."""

    def represent_none(self, _):
        return self.represent_scalar("tag:yaml.org,2002:null", "")


CatalogDumper.add_representer(type(None), CatalogDumper.represent_none)
CatalogDumper.add_representer(
    Quoted, lambda dumper, value: dumper.represent_scalar("tag:yaml.org,2002:str", value, style='"'),
)
CatalogDumper.add_representer(
    InlineList, lambda dumper, value: dumper.represent_sequence(
        "tag:yaml.org,2002:seq", [Quoted(item) for item in value], flow_style=True,
    ),
)


class CatalogLoader(yaml.SafeLoader):
    """Carry explicit double quotes from the catalog source to v1."""

    def construct_string(self, node):
        value = self.construct_scalar(node)
        return Quoted(value) if node.style == '"' else value


CatalogLoader.add_constructor("tag:yaml.org,2002:str", CatalogLoader.construct_string)


def load_catalog_yaml(text):
    loader = CatalogLoader(text)
    try:
        return loader.get_single_data()
    finally:
        loader.dispose()


def path_within(path, directory):
    resolved = path.resolve()
    if not resolved.is_relative_to(directory):
        raise ValueError(f"{path}: path resolves outside {directory}")
    return resolved


def read_yaml(path, models, payload=None):
    text = path_within(path, models).read_text(encoding="utf-8")
    document = load_catalog_yaml(text) if payload is None else yaml.safe_load(text)
    if not isinstance(document, dict):
        raise ValueError(f"{path}: expected a YAML mapping")
    if payload is None:
        return document

    # Copy these upstream blocks verbatim except for indentation. Dumping the
    # parsed data again would change comments, scalar styles and guide wrapping.
    _, separator, content = text.partition(f"\n{payload}:\n")
    if not separator or next(reversed(document)) != payload or not isinstance(document[payload], dict):
        raise ValueError(f"{path}: expected {payload} as the last block mapping")
    if not content.endswith("\n"):
        content += "\n"
    return document, f"{payload}:\n" + content


def fields(mapping, required, optional=()):
    if not isinstance(mapping, dict) or any(not isinstance(key, str) for key in mapping):
        raise ValueError("expected a mapping with string keys")
    missing = set(required) - mapping.keys()
    extra = mapping.keys() - set(required) - set(optional)
    if missing or extra:
        raise ValueError(f"unexpected fields {sorted(extra)}, missing fields {sorted(missing)}")


def check_string_list(values, field):
    if not isinstance(values, list) or any(not isinstance(value, str) or not value for value in values):
        raise ValueError(f"{field} must be a list of nonempty strings")


class RecipeRedirectHandler(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None  # A pinned recipe must come from its validated URL.


def fetch_recipe(url):
    with build_opener(RecipeRedirectHandler()).open(url, timeout=15) as response:
        return response.read()


def read_recipe(path, models, cache):
    pin = read_yaml(path, models)
    fields(pin, ("version", "repo", "commit", "path", "sha256", "serve"), ("variant",))
    if pin["repo"] != VLLM_REPO or pin["version"] != VLLM_VERSION:
        raise ValueError(f"expected recipe repository {VLLM_REPO} and version {VLLM_VERSION}")
    commit = pin["commit"]
    if not isinstance(commit, str) or not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ValueError("expected a vLLM recipe commit of 40 lowercase hex characters")
    recipe_path = pin["path"]
    if (
        not isinstance(recipe_path, str)
        or ".." in recipe_path
        or not re.fullmatch(r"recipes/models/(?:[\w-]+/)*[\w.-]+\.yaml", recipe_path, flags=re.ASCII)
    ):
        raise ValueError("expected a relative recipe YAML path under recipes/models/ with no '..'")
    digest = pin["sha256"]
    if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise ValueError("expected a lowercase SHA-256 for the vLLM recipe")

    cached = cache / f"{digest}.yaml"
    try:
        raw = path_within(cached, cache).read_bytes()
    except FileNotFoundError:
        url = f"https://raw.githubusercontent.com/{VLLM_REPO}/{commit}/{recipe_path}"
        try:
            raw = fetch_recipe(url)
        except (OSError, HTTPException) as exc:
            raise ValueError(
                f"vLLM recipe unavailable from {url}: {exc}. "
                f"No cached recipe at {cached}. Connect to GitHub or restore the cache."
            ) from exc
        verify_recipe(raw, digest, url)
        write_file(cached, raw, cache)
    else:
        verify_recipe(raw, digest, cached)

    upstream = yaml.safe_load(raw)
    if not isinstance(upstream, dict):
        raise ValueError("expected the vLLM recipe to be a YAML mapping")
    content = raw.decode("utf-8")
    if not content.endswith("\n"):
        content += "\n"
    return pin, upstream, "recipe:\n" + indent(content, "  ", keep_indent)


def verify_recipe(raw, expected, source):
    actual = sha256(raw).hexdigest()
    if actual != expected:
        raise ValueError(f"vLLM recipe SHA-256 mismatch for {source}: expected {expected}, got {actual}")


def recipe_parsers(upstream, variant, repo):
    model = upstream["model"]
    selection = upstream.get("variants", {}).get("default", {}) if variant is None else upstream["variants"][variant]
    if selection.get("model_id", model["model_id"]).lower() != repo.lower():
        raise ValueError("vLLM recipe variant does not match the Hugging Face repo")

    features = upstream.get("features", {})
    args = list(model.get("base_args") or [])
    for feature in ("tool_calling", "reasoning"):
        args.extend(features.get(feature, {}).get("args") or [])
    args.extend(selection.get("extra_args") or [])

    return {
        PARSER_FLAGS[flag]: value
        for flag, value in argument_values(args, PARSER_FLAGS).items()
    }


def argument_values(args, flags):
    values = {}
    for index, arg in enumerate(args):
        flag, equals, value = arg.partition("=")
        if flag not in flags:
            continue
        if not equals:
            value = args[index + 1] if index + 1 < len(args) else ""
        if not value or value.startswith("--"):
            raise ValueError(f"missing value for {flag}")
        values[flag] = value
    return values


def context_length(config, recipe_model, source):
    if source == "recipeContextLength":
        return recipe_model["context_length"]
    if source == "recipeMaxModelLen":
        flag = "--max-model-len"
        return int(argument_values(recipe_model["base_args"], (flag,))[flag])
    if source != "checkpoint":
        raise ValueError(f"unknown context source {source!r}")
    return (
        config.get("max_position_embeddings")
        or (config.get("text_config") or {}).get("max_position_embeddings")
        or config.get("max_sequence_length")
    )


def build_model(hf, armada, recipe, upstream):
    """Join the sources using recipe defaults and reviewed catalog decisions."""
    fields(hf, ("repo", "revision", "license", "requiresAuth", "copied", "weightsBytes", "safetensorsFiles", "content"))
    fields(armada, ("checkpoint", "catalog", "research", "v1Format"), ("v1Notes",))
    catalog = armada["catalog"]
    fields(catalog, (*CATALOG_FIELDS, "resourceRequirements", "tracking"), ("licenseOverride", "securityScan"))

    if not re.fullmatch(r"[\w.-]+/[\w.-]+", hf["repo"]):
        raise ValueError("expected a Hugging Face organization/model")
    if not re.fullmatch(r"[0-9a-f]{40}", hf["revision"]):
        raise ValueError("Hugging Face revision must be a full commit SHA")
    for key in ("weightsBytes", "safetensorsFiles"):
        if type(hf[key]) is not int or hf[key] < 1:
            raise ValueError(f"{key} must be a positive integer")

    url = f"https://huggingface.co/{hf['repo']}"
    license_label = hf["license"]
    if "licenseOverride" in catalog:
        override = catalog["licenseOverride"]
        fields(override, ("value", "reason"))
        if not override["reason"]:
            raise ValueError("catalog license override needs a reason")
        license_label = override["value"]
    source = {
        "type": "huggingface",
        "revision": Quoted(hf["revision"]),
        "version": Quoted(""),
        "repository": Quoted(url),
        "requiresAuth": hf["requiresAuth"],
        "license": Quoted(license_label),
        "containerImage": Quoted(""),
        "apiEndpoint": Quoted(""),
    }

    serve = recipe["serve"]
    fields(serve, ("dType",), ("contextSource",))
    check_string_list(catalog["tags"], "tags")
    check_string_list(serve["dType"], "dType")
    context = context_length(hf["content"], upstream["model"], serve.get("contextSource", "checkpoint"))
    if type(context) is not int or context <= 0:
        raise ValueError("expected a positive catalog context length")
    config = {"maxPositionEmbeddings": context}
    parsers = recipe_parsers(upstream, recipe.get("variant"), hf["repo"])
    overrides = armada["research"].get("parserOverrides", {})
    fields(overrides, (), PARSER_FLAGS.values())
    parsers.update(overrides)
    for field in PARSER_FLAGS.values():
        if parsers.get(field) is not None:
            config[field] = parsers[field]

    model = {"modelId": hf["repo"]}
    model.update((field, catalog[field]) for field in CATALOG_FIELDS[:-1])
    model["tags"] = InlineList(catalog["tags"])
    model["logoUrl"] = Quoted(catalog["logoUrl"])
    model.update(
        repoUrl=Quoted(url),
        provider="huggingface",
        modelProvider=catalog["modelProvider"],
        source=source,
        resourceRequirements=catalog["resourceRequirements"],
        dType=InlineList(serve["dType"]),
        config=config,
    )
    return model


def dump_yaml(value):
    return yaml.dump(value, Dumper=CatalogDumper, sort_keys=False, width=4096, allow_unicode=True)


def metadata_text(hf, hf_content, armada, recipe, recipe_content):
    research = armada["research"]
    catalog = armada["catalog"]
    style = armada["v1Format"]
    fields(style, ("recipeCopied",), ("compactMetadata", "securityScanAfterHfConfig"))
    decisions = {
        key: Quoted(research[key]) if isinstance(research[key], str) else research[key]
        for key in ("makerCountry", "makerRegion", "sovereignAligned", "sovereignReason")
    }
    security_scan = ""
    if "securityScan" in catalog:
        security_scan = indent(dump_yaml({"securityScan": catalog["securityScan"]}), "  ")
    header = dump_yaml({"metadata": decisions})

    repo = hf["repo"]
    revision = hf["revision"]
    hf_header = {
        "source": "huggingface",
        "repo": repo,
        "revision": Quoted(revision),
        "file": "config.json",
        "url": f"https://huggingface.co/{repo}/blob/{revision}/config.json",
        "copied": Quoted(hf["copied"]),
    }
    count = hf["safetensorsFiles"]
    plural = "" if count == 1 else "s"
    weight_comment = f"# Hugging Face tree API at {revision}, {count} selected safetensors file{plural}.\n"
    weights = dump_yaml({"weightsBytes": hf["weightsBytes"]})
    hf_block = "  hfConfig:\n" + indent(dump_yaml(hf_header) + weight_comment + weights + hf_content, "    ", keep_indent)

    path = recipe["path"]
    version = recipe["version"]
    recipe_header = {
        "source": VLLM_REPO,
        "version": version,
        "path": path,
        "url": f"https://github.com/{VLLM_REPO}/blob/{version}/{path}",
        "copied": Quoted(style["recipeCopied"]),
    }
    if "recipeNote" in research:
        recipe_header["note"] = Quoted(research["recipeNote"])
    recipe_block = "  vllmRecipe:\n" + indent(dump_yaml(recipe_header) + recipe_content, "    ", keep_indent)

    if style.get("securityScanAfterHfConfig"):
        return header + hf_block + security_scan + recipe_block
    return header + security_scan + hf_block + recipe_block


def keep_indent(line):
    return line != "\n"


def yaml_text(hf, hf_content, armada, recipe, upstream, recipe_content):
    body = build_model(hf, armada, recipe, upstream)
    notes = armada.get("v1Notes", "")
    comments = "".join(f"#{' ' + line if line else ''}\n" for line in notes.splitlines())
    gap = "" if armada["v1Format"].get("compactMetadata") else "\n"
    tracking = dump_yaml({"tracking": armada["catalog"]["tracking"]})
    metadata = metadata_text(hf, hf_content, armada, recipe, recipe_content)
    return (comments + dump_yaml(body) + gap + metadata + "\n" + tracking).encode("utf-8")


def build_catalog(root):
    root = root.resolve()
    models = root / "models"
    sources = models / "sources"
    armada_dir = path_within(sources / "armada", models)
    hf_dir = path_within(sources / "huggingface", models)
    recipe_dir = path_within(sources / "vllm" / VLLM_VERSION, models)
    armada_paths = sorted(armada_dir.glob("*.yaml"))
    if not armada_paths:
        raise ValueError(f"no catalog entries in {armada_dir}")

    result = {}
    used_hf = set()
    used_recipes = set()
    for path in armada_paths:
        try:
            armada = read_yaml(path, models)
            checkpoint = armada["checkpoint"]
            if not re.fullmatch(r"[\w.-]+", checkpoint):
                raise ValueError("checkpoint must be a source filename stem")
            hf_path = hf_dir / f"{checkpoint}.yaml"
            recipe_path = recipe_dir / path.name
            hf, hf_content = read_yaml(hf_path, models, "content")
            recipe, upstream, recipe_content = read_recipe(recipe_path, models, root / RECIPE_CACHE)
            result[models / "v1" / path.name] = yaml_text(hf, hf_content, armada, recipe, upstream, recipe_content)
            used_hf.add(hf_path)
            used_recipes.add(recipe_path)
        except (KeyError, TypeError, ValueError, OSError, yaml.YAMLError) as exc:
            raise ValueError(f"{path.name}: {exc}") from exc

    for directory, used in ((hf_dir, used_hf), (recipe_dir, used_recipes)):
        unused = set(directory.glob("*.yaml")) - used
        if unused:
            raise ValueError("unused model sources: " + ", ".join(str(p.relative_to(root)) for p in sorted(unused)))
    return result


def write_file(path, content, directory):
    path_within(path, directory)
    # Replace a symlink at the destination itself after checking its target.
    path = path_within(path.parent, directory) / path.name
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        temporary_path = Path(temp.name)
        try:
            temp.write(content)
            temp.close()
            temporary_path.chmod(0o644)
            temporary_path.replace(path)
        finally:
            temporary_path.unlink(missing_ok=True)


def main(argv=None, root=ROOT):
    # The catalog root comes from this file's location, never from the command line.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="compare with committed output without writing")
    args = parser.parse_args(argv)

    try:
        root = Path(root).resolve()
        models = root / "models"
        generated = build_catalog(root)
        output = models / "v1"
        path_within(output, models)
        existing = {
            path for path in output.rglob("*")
            if path.suffix.lower() in (".yaml", ".yml") and path_within(path, models).is_file()
        }
        stale = existing - generated.keys()
        for path in sorted(stale):
            print(f"stale output: {path.relative_to(root)}")
        if args.check:
            drift = []
            for path, content in generated.items():
                resolved = path_within(path, models)
                if path not in existing or resolved.read_bytes() != content:
                    drift.append(path)
                    print(f"{'changed' if path in existing else 'missing'} output: {path.relative_to(root)}")
            if drift or stale:
                print("Rebuild with tools/build and remove any stale output.")
                return 1
        elif stale:
            print("Remove stale output before rebuilding.")
        else:
            for path, content in generated.items():
                resolved = path_within(path, models)
                if path not in existing or resolved.read_bytes() != content:
                    write_file(path, content, models)
        if stale:
            return 1
    except (ValueError, OSError) as exc:
        parser.exit(1, f"{exc}\n")

    print(f"{'Checked' if args.check else 'Built'} {len(generated)} models.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
