#!/usr/bin/env python3
"""Build the Bridge v1 model files from per-model sources."""

import argparse
from datetime import UTC, date, datetime
from difflib import SequenceMatcher
from hashlib import sha256
from http.client import HTTPException
from pathlib import Path
import re
import shlex
import sys
from tempfile import NamedTemporaryFile
from textwrap import indent
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, build_opener

import yaml

ROOT = Path(__file__).resolve().parents[1]
V1_RECIPE_RELEASE = "v0.34.0"
SOURCE_MAX_AGE_DAYS = 30
SOURCE_FIELDS = ("repo", "commit", "upstream_commit_date", "retrieved")
VLLM_REPO = "vllm-project/vllm"
RECIPE_CACHE = Path(".cache/vllm-recipes")
SGLANG_REPO = "sgl-project/sglang"
SGLANG_CACHE = Path(".cache/sglang-sources")
NIM_CACHE = Path(".cache/nim-metadata")
MODEL_PART = r"[A-Za-z0-9][A-Za-z0-9._-]*"
HF_REPO = re.compile(rf"(?P<org>{MODEL_PART})/(?P<model>{MODEL_PART})")
NGC_NIM = re.compile(r"nim/(?P<team>[a-z0-9][a-z0-9-]*)/(?P<name>[a-z0-9][a-z0-9.-]*)")
NIM_TAG = re.compile(r"[0-9]+\.[0-9]+(?:\.[0-9]+)?(?:-[A-Za-z0-9]+(?:[.-][A-Za-z0-9]+)*)?")
RESERVED_ORGS = ("v1", "knowledge")
RELEASE = re.compile(r"v[0-9]+\.[0-9]+\.[0-9]+(?:rc[0-9]+|-[A-Za-z0-9]+(?:[.-][A-Za-z0-9]+)*)?")
CATALOG_FIELDS = (
    "name", "description", "type", "version", "tags",
)
PROVIDER_FIELDS = ("modelProvider", "logoUrl")
ORGANIZATIONS = Path("models/knowledge/organizations.yaml")
SERVING_SIGNALS = (
    "exact checkpoint launch test", "base_model launch test", "chat-template markers",
    "tokenizer format", "checkpoint config", "recipe", "class only",
)
SERVING_FIELDS = (
    "toolCallParser", "reasoningParser", "maxPositionEmbeddings", "recipeContextLength", "recommendedGpus", "flags",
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


def source_directory(path, parent):
    if path_within(path, parent) != path:
        raise ValueError(f"{path}: expected a regular catalog directory")
    return path


def model_dir(root, repo):
    """Return the source path that corresponds to a Hugging Face repository ID."""
    match = HF_REPO.fullmatch(repo) if isinstance(repo, str) else None
    if match is None:
        raise ValueError(f"invalid Hugging Face organization/model: {repo!r}")
    org, model = match["org"].lower(), match["model"].lower()
    if org in RESERVED_ORGS:
        raise ValueError(f"Hugging Face organization {org!r} is reserved in models/")
    models = source_directory(root / "models", root)
    org_dir = source_directory(models / org, models)
    return source_directory(org_dir / model, org_dir)


def iter_model_dirs(root):
    models = source_directory(root / "models", root)
    for org in sorted(models.iterdir()):
        if org.name in RESERVED_ORGS:
            source_directory(org, models)
            if any(org.glob("*/armada.yaml")) or any(org.glob("*/huggingface.yaml")):
                raise ValueError(f"{org}: reserved organization directory contains model sources")
            continue
        if not org.is_dir() and not org.is_symlink():
            continue
        source_directory(org, models)
        if not re.fullmatch(MODEL_PART, org.name) or org.name != org.name.lower():
            raise ValueError(f"{org}: expected a lowercase Hugging Face organization directory")
        for entry in sorted(org.iterdir()):
            if not entry.is_dir() and not entry.is_symlink():
                continue
            source_directory(entry, org)
            if not re.fullmatch(MODEL_PART, entry.name) or entry.name != entry.name.lower():
                raise ValueError(f"{entry}: expected a lowercase Hugging Face model directory")
            yield entry


def catalog_filename(value):
    if not isinstance(value, str) or not re.fullmatch(rf"{MODEL_PART}\.yaml", value):
        raise ValueError(f"catalog_filename must be a plain YAML basename, got {value!r}")
    return value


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


def read_organizations(root):
    models = source_directory(root / "models", root)
    knowledge = source_directory(models / "knowledge", models)
    organizations = {}
    for org, identity in read_yaml(root / ORGANIZATIONS, knowledge).items():
        if not isinstance(org, str) or not re.fullmatch(MODEL_PART, org) or org.lower() in organizations:
            raise ValueError(f"{ORGANIZATIONS}: invalid or duplicate Hugging Face organization {org!r}")
        fields(identity, ("modelProvider", "company"), ("logoUrl", "companySource"))
        provider, company = identity["modelProvider"], identity["company"]
        logo = identity.get("logoUrl", "")
        if not isinstance(provider, str) or not provider.strip():
            raise ValueError(f"{ORGANIZATIONS}: {org} needs a nonempty modelProvider")
        if not isinstance(company, str) or not company.strip():
            raise ValueError(f"{ORGANIZATIONS}: {org} needs a nonempty company")
        if company != provider or "companySource" in identity:
            source = identity.get("companySource")
            url = urlsplit(source) if isinstance(source, str) else None
            if url is None or url.scheme != "https" or not url.hostname:
                raise ValueError(f"{ORGANIZATIONS}: {org} needs an HTTPS companySource URL")
        url = urlsplit(logo) if isinstance(logo, str) else None
        if url is None or (logo and (url.scheme != "https" or not url.hostname)):
            raise ValueError(f"{ORGANIZATIONS}: {org} logoUrl must be an HTTPS URL or empty")
        organizations[org.lower()] = (org, {"modelProvider": provider, "logoUrl": logo, "company": company})
    return organizations


def organization(organizations, repo):
    match = HF_REPO.fullmatch(repo) if isinstance(repo, str) else None
    if match is None:
        raise ValueError(f"invalid Hugging Face organization/model: {repo!r}")
    org = match["org"]
    if org.lower() not in organizations:
        raise ValueError(f"Hugging Face organization {org!r} is missing. Add it to {ORGANIZATIONS}.")
    return organizations[org.lower()]


def attribution(organizations, repo, base_models):
    """Return the checkpoint publisher and candidate base model providers."""
    org, publisher = organization(organizations, repo)
    providers = dict(organization(organizations, base) for base in base_models)
    return publisher, providers or {org: publisher}


def catalog_attribution(armada, providers):
    catalog = armada["catalog"]
    values = {}
    sources = {}
    for field in PROVIDER_FIELDS:
        if field in catalog:
            value = catalog[field]
            source = f"armada.catalog.{field}"
        elif len(providers) == 1:
            (org, identity), = providers.items()
            value = identity[field]
            source = f"{ORGANIZATIONS}#{org}.{field}"
        else:
            names = ", ".join(providers)
            raise ValueError(f"base model organizations {names} differ. Set catalog.{field} in armada.yaml.")
        if not isinstance(value, str):
            raise ValueError(f"catalog.{field} must be a string")
        if field == "modelProvider" and not value.strip():
            raise ValueError("catalog.modelProvider must be nonempty")
        values[field] = value
        sources[field] = source
    return values, sources


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None  # Pinned inputs must come from their validated URLs.


def fetch_recipe(url):
    with build_opener(NoRedirect()).open(url, timeout=15) as response:
        return response.read()


def recipe_url(commit, recipe_path):
    revision = re.fullmatch(r"[0-9a-f]{40}", commit) if isinstance(commit, str) else None
    if revision is None:
        raise ValueError("expected a vLLM recipe commit of 40 lowercase hex characters")
    path = None
    if isinstance(recipe_path, str) and ".." not in recipe_path:
        path = re.fullmatch(r"recipes/models/((?:[\w-]+/)*[\w.-]+\.yaml)", recipe_path, flags=re.ASCII)
    if path is None:
        raise ValueError("expected a relative recipe YAML path under recipes/models/ with no '..'")
    return f"https://raw.githubusercontent.com/{VLLM_REPO}/{revision[0]}/recipes/models/{path[1]}"


def calendar_date(value, label):
    message = f"{label} must be a valid YYYY-MM-DD date"
    if not isinstance(value, str) or not re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", value):
        raise ValueError(message)
    try:
        return date.fromisoformat(value)
    except ValueError as exc:
        raise ValueError(message) from exc


def validate_source(source, allow_unknown_commit_date=False):
    fields(source, SOURCE_FIELDS)
    for key in ("repo", "commit"):
        if not isinstance(source[key], str) or not source[key].strip():
            raise ValueError(f"source.{key} must be a nonempty string")
    if source["upstream_commit_date"] is not None or not allow_unknown_commit_date:
        calendar_date(source["upstream_commit_date"], "source.upstream_commit_date")
    calendar_date(source["retrieved"], "source.retrieved")


def warn_stale_source(source, manifest):
    age = (datetime.now(UTC).date() - calendar_date(source["retrieved"], "source.retrieved")).days
    if age > SOURCE_MAX_AGE_DAYS:
        print(
            f"warning: {manifest}: source retrieved {source['retrieved']} "
            f"is older than {SOURCE_MAX_AGE_DAYS} days",
            file=sys.stderr,
        )


def validate_recipe_pin(pin, snapshot):
    fields(
        pin, (
            "snapshot_date", "source", "path", "sha256", "upstream", "launched_on", "serve",
            "recommendations", "recommendation_sources",
        ),
        ("variant", "fallback_reason"),
    )
    if pin["snapshot_date"] != snapshot:
        raise ValueError("snapshot_date must match the vLLM filename")
    source = pin["source"]
    validate_source(source)
    if source["repo"] != VLLM_REPO:
        raise ValueError(f"expected recipe repository {VLLM_REPO}")
    if source["retrieved"] != snapshot:
        raise ValueError("source.retrieved must match snapshot_date")
    if "fallback_reason" in pin:
        reason = pin["fallback_reason"]
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("fallback_reason must be a nonempty string")
    validate_recipe_ref(source["commit"], pin)
    if not isinstance(pin["upstream"], dict) or not isinstance(pin["recommendations"], dict):
        raise ValueError("upstream and recommendations must be mappings")
    sources = pin["recommendation_sources"]
    fields(sources, pin["recommendations"])
    if any(not isinstance(source, str) or not source.strip() for source in sources.values()):
        raise ValueError("recommendation_sources entries must be nonempty strings")
    launches = pin["launched_on"]
    if not isinstance(launches, list):
        raise ValueError("launched_on must be a list")
    for launch in launches:
        fields(launch, ("source",), ("date", "runtime", "version", "image", "commit", "settings"))
        if not isinstance(launch["source"], str) or not launch["source"].strip():
            raise ValueError("launched_on entries require a nonempty source")
        if "date" in launch:
            calendar_date(launch["date"], "launched_on date")
        if "settings" in launch and not isinstance(launch["settings"], dict):
            raise ValueError("launched_on settings must be a mapping")


def validate_recipe_ref(commit, pin):
    recipe_url(commit, pin["path"])
    validate_digest(pin["sha256"], "vLLM recipe")


def validate_digest(digest, label):
    if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise ValueError(f"expected a lowercase SHA-256 for the {label}")


def read_pinned_source(url, digest, cached, label):
    cache = cached.parent
    try:
        raw = path_within(cached, cache).read_bytes()
    except FileNotFoundError:
        try:
            raw = fetch_recipe(url)
        except (OSError, HTTPException) as exc:
            raise ValueError(
                f"{label} unavailable from {url}: {exc}. "
                f"No cached {'recipe' if label == 'vLLM recipe' else 'source'} at {cached}. "
                "Connect to the source or restore the cache."
            ) from exc
        source = url
    else:
        source = cached
    actual = sha256(raw).hexdigest()
    if actual != digest:
        raise ValueError(f"{label} SHA-256 mismatch for {source}: expected {digest}, got {actual}")
    if source == url:
        write_file(cached, raw, cache)
    return raw


def read_recipe(pin, cache, commit):
    digest = pin["sha256"]
    cached = cache / f"{digest}.yaml"
    url = recipe_url(commit, pin["path"])
    raw = read_pinned_source(url, digest, cached, "vLLM recipe")

    upstream = yaml.safe_load(raw)
    if not isinstance(upstream, dict):
        raise ValueError("expected the vLLM recipe to be a YAML mapping")
    content = raw.decode("utf-8")
    if not content.endswith("\n"):
        content += "\n"
    return upstream, "recipe:\n" + indent(content, "  ", keep_indent)


def ngc_nim_id(value):
    return isinstance(value, str) and NGC_NIM.fullmatch(value) and ".." not in value


def source_ids(hf):
    # Snapshots created before the runtime folders only have the top-level repo.
    ids = hf.get("ids", {"huggingface": hf["repo"]})
    fields(ids, ("huggingface",), ("ngc_nim",))
    if ids["huggingface"] != hf["repo"]:
        raise ValueError("ids.huggingface must match the Hugging Face repo")
    if "ngc_nim" in ids and not ngc_nim_id(ids["ngc_nim"]):
        raise ValueError("ids.ngc_nim must be an NGC NIM path (nim/team/name)")
    return ids


def check_text_fields(mapping, keys):
    for key in keys:
        value = mapping[key]
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{key} must be a nonempty string")


def check_parallelism(choice, key):
    if key in choice and (type(choice[key]) is not int or choice[key] < 1):
        raise ValueError(f"{key} must be a positive integer")


def serve_choices(serve, required=()):
    fields(serve, ("choices", *required))
    choices = serve["choices"]
    if not isinstance(choices, list) or not choices:
        raise ValueError("serve.choices must be a nonempty list")
    return choices


def validate_sglang_pin(pin, version, hf_repo):
    fields(pin, ("version", "source", "path", "sha256", "sources", "serve"))
    calendar_date(version, "SGLang filename")
    source = pin["source"]
    validate_source(source)
    if source["repo"] != SGLANG_REPO or pin["version"] != version:
        raise ValueError(f"expected SGLang repository {SGLANG_REPO} and version {version}")
    if source["retrieved"] != version:
        raise ValueError("SGLang filename must match source.retrieved")
    commit = source["commit"]
    if not isinstance(commit, str) or not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ValueError("expected a SGLang commit of 40 lowercase hex characters")
    fields(pin["sources"], ("command",))
    command = pin["sources"]["command"]
    fields(command, ("path", "sha256"))
    page_pattern = r"docs/cookbook/(?:[\w.-]+/)*[\w.-]+\.mdx"
    snippet_pattern = r"docs/src/snippets/(?:[\w.-]+/)*[\w.-]+\.jsx"
    sources = []
    for source, pattern in ((pin, page_pattern), (command, f"(?:{page_pattern}|{snippet_pattern})")):
        path, digest = source["path"], source["sha256"]
        if not isinstance(path, str) or ".." in path or not re.fullmatch(pattern, path, flags=re.ASCII):
            raise ValueError("invalid SGLang cookbook or command source path")
        validate_digest(digest, "SGLang source")
        sources.append((f"https://raw.githubusercontent.com/{SGLANG_REPO}/{commit}/{path}", digest))
    for choice in serve_choices(pin["serve"]):
        required = ("modelId", "toolCallParser", "reasoningParser", "command", "validation")
        fields(choice, required, ("gpu", "tensorParallelSize", "image"))
        check_text_fields(choice, choice.keys() - {"tensorParallelSize"})
        if choice["modelId"] != hf_repo or choice["validation"] != "from SGLang cookbook, not tested":
            raise ValueError("SGLang choices require the Hugging Face repo ID and untested cookbook attribution")
        check_parallelism(choice, "tensorParallelSize")
    return sources


def validate_nim_pin(pin, version, ngc_id):
    fields(
        pin, ("version", "source", "path", "sourceUrl", "sha256", "serve"),
        ("sharedExperimental", "profileSourceUrl"),
    )
    shared = pin.get("sharedExperimental", False)
    if type(shared) is not bool or ("profileSourceUrl" in pin) != shared:
        raise ValueError("shared experimental NIMs require a profileSourceUrl")
    if not NIM_TAG.fullmatch(version) or pin["version"] != version:
        raise ValueError("NIM version must match the filename and use a numbered container tag")
    source = pin["source"]
    validate_source(source, allow_unknown_commit_date=True)
    if source["commit"] != version:
        raise ValueError("NIM source.commit must match the pinned image tag")
    if not ngc_nim_id(ngc_id) or source["repo"] != f"nvcr.io/{ngc_id}":
        raise ValueError("NIM repo must match ids.ngc_nim")
    path = f"/v2/{ngc_id}/{version}/metadata"
    validation = "from NVIDIA NIM Metadata API, not tested"
    if shared:
        path = f"/v2/repos/{ngc_id}/tags/{version}"
        validation = "from NVIDIA NGC and NIM docs, not tested"
        docs = pin["profileSourceUrl"]
        if not isinstance(docs, str) or not docs.startswith("https://docs.nvidia.com/nim/"):
            raise ValueError("offer NVIDIA NIM docs as the shared profile source")
    url = f"https://api.ngc.nvidia.com{path}"
    if pin["path"] != path or pin["sourceUrl"] != url:
        raise ValueError("expected the allowlisted NGC metadata URL for the pinned image and tag")
    validate_digest(pin["sha256"], "NIM metadata")
    serve = pin["serve"]
    choices = serve_choices(serve, ("validation",))
    if serve["validation"] != validation:
        raise ValueError("NIM choices require untested upstream attribution")
    for choice in choices:
        if shared:
            fields(choice, ("gpu", "precision", "tensorParallelSize", "inferenceBackend"), ("pipelineParallelSize",))
        else:
            fields(
                choice, ("profileId", "tensorParallelSize", "inferenceBackend"),
                ("gpu", "precision", "pipelineParallelSize"),
            )
            validate_digest(choice["profileId"], "NIM profile ID")
        text_fields = choice.keys() - {"tensorParallelSize", "pipelineParallelSize"}
        if choice["inferenceBackend"] is None:
            text_fields.remove("inferenceBackend")
        check_text_fields(choice, text_fields)
        check_parallelism(choice, "tensorParallelSize")
        check_parallelism(choice, "pipelineParallelSize")
    return [(url, pin["sha256"])]


def recipe_version_fields(upstream):
    keys = ("min_vllm_version", "nightly_required", "docker_image", "install")

    def copy_fields(mapping, keys):
        return {key: mapping[key] for key in keys if key in mapping}

    result = {}
    if meta := copy_fields(upstream.get("meta", {}), ("hardware",)):
        result["meta"] = meta
    if model := copy_fields(upstream["model"], (*keys, "base_args")):
        result["model"] = model
    if overrides := {
        name: projection
        for name, override in upstream.get("hardware_overrides", {}).items()
        if (projection := copy_fields(override, ("docker_image", "extra_args")))
    }:
        result["hardware_overrides"] = overrides
    features = {}
    for name, feature in upstream.get("features", {}).items():
        modes = {
            mode: projection for mode, settings in feature.get("modes", {}).items()
            if (projection := copy_fields(settings, ("args", "hardware")))
        }
        projection = copy_fields(feature, ("args", "hardware"))
        if modes:
            projection["modes"] = modes
        if projection:
            features[name] = projection
    if features:
        result["features"] = features
    variants = {}
    for name, variant in upstream.get("variants", {}).items():
        projection = copy_fields(variant, (*keys, "supported_hardware", "extra_args"))
        overrides = {}
        for gpu, override in variant.get("hardware_overrides", {}).items():
            if metadata := copy_fields(override, ("docker_image", "install", "extra_args")):
                overrides[gpu] = metadata
        if overrides:
            projection["hardware_overrides"] = overrides
        if projection:
            variants[name] = projection
    if variants:
        result["variants"] = variants
    presets = {}
    for name, preset in upstream.get("presets", {}).items():
        projection = copy_fields(preset, ("image",))
        points = {
            key: {"image": point["image"]}
            for key, point in preset.get("points", {}).items()
            if "image" in point
        }
        if points:
            projection["points"] = points
        if projection:
            presets[name] = projection
    if presets:
        result["presets"] = presets
    return result


def recipe_arg_sources(upstream, variant, repo):
    model = upstream["model"]
    selected = variant or "default"
    selection = upstream.get("variants", {}).get("default", {}) if variant is None else upstream["variants"][variant]
    if selection.get("model_id", model["model_id"]).lower() != repo.lower():
        raise ValueError("vLLM recipe variant does not match the Hugging Face repo")

    features = upstream.get("features", {})
    groups = {"model.base_args": model.get("base_args")}
    for feature in ("tool_calling", "reasoning"):
        groups[f"features.{feature}.args"] = features.get(feature, {}).get("args")
    groups[f"variants.{selected}.extra_args"] = selection.get("extra_args")
    return {field: args for field, args in groups.items() if args}


def recipe_args(upstream, variant, repo):
    return [arg for group in recipe_arg_sources(upstream, variant, repo).values() for arg in group]


def recipe_parsers(upstream, variant, repo):
    args = recipe_args(upstream, variant, repo)
    return {PARSER_FLAGS[flag]: value for flag, value in argument_values(args, PARSER_FLAGS).items()}


def add_checkpoint_position(config, settings, sources):
    for prefix, section in (("content", config), ("content.text_config", config.get("text_config") or {})):
        value = section.get("max_position_embeddings")
        if type(value) is int and value > 0:
            settings["maxPositionEmbeddings"] = value
            sources["maxPositionEmbeddings"] = f"../huggingface.yaml#{prefix}.max_position_embeddings"
            return


def recipe_recommendations(upstream, variant, repo, config, path, commit):
    reference = f"{path}@{commit}"
    settings = {}
    sources = {}
    groups = recipe_arg_sources(upstream, variant, repo)
    located_args = [(field, arg) for field, group in groups.items() for arg in group]
    args = [arg for _, arg in located_args]
    parsers = argument_values(args, PARSER_FLAGS)
    for index, (field, arg) in enumerate(located_args):
        flag, equals, _ = arg.partition("=")
        if flag in parsers:
            value_field = field if equals else located_args[index + 1][0]
            citation = field if field == value_field else f"{field}, {value_field}"
            key = PARSER_FLAGS[flag]
            settings[key] = parsers[flag]
            sources[key] = f"{reference}#{citation}"
    if "context_length" in upstream["model"]:
        settings["recipeContextLength"] = upstream["model"]["context_length"]
        sources["recipeContextLength"] = f"{reference}#model.context_length"
    add_checkpoint_position(config, settings, sources)
    if args:
        settings["flags"] = args
        sources["flags"] = f"{reference}#{', '.join(groups)}"
    return settings, sources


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


def build_model(hf, armada, recipe, upstream, identity):
    """Join the sources using recipe defaults and reviewed catalog decisions."""
    fields(
        hf,
        ("repo", "revision", "license", "requiresAuth", "copied", "weightsBytes", "safetensorsFiles", "content"),
        ("checkpointPublisher", "ids"),
    )
    fields(
        armada,
        ("catalog_filename", "catalog", "research", "v1Format"),
        (
            "v1Notes", "targeted_releases", "targeted_snapshots", "base_model", "baseModelReview", "status", "parserSuggestions",
            "architectureReview", "research_required", "runtimes",
        ),
    )
    catalog = armada["catalog"]
    fields(
        catalog, (*CATALOG_FIELDS, "resourceRequirements", "tracking"),
        (*PROVIDER_FIELDS, "licenseOverride", "securityScan"),
    )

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
    model.update((field, catalog[field]) for field in CATALOG_FIELDS)
    model["tags"] = InlineList(catalog["tags"])
    model["logoUrl"] = Quoted(identity["logoUrl"])
    model.update(
        repoUrl=Quoted(url),
        provider="huggingface",
        modelProvider=identity["modelProvider"],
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
    version = recipe["source"]["commit"]
    if recipe["snapshot_date"] == style["recipeCopied"] and V1_RECIPE_RELEASE in armada.get("targeted_releases", ()):
        version = V1_RECIPE_RELEASE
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


def yaml_text(body, hf, hf_content, armada, recipe, recipe_content):
    notes = armada.get("v1Notes", "")
    comments = "".join(f"#{' ' + line if line else ''}\n" for line in notes.splitlines())
    gap = "" if armada["v1Format"].get("compactMetadata") else "\n"
    tracking = dump_yaml({"tracking": armada["catalog"]["tracking"]})
    metadata = metadata_text(hf, hf_content, armada, recipe, recipe_content)
    return (comments + dump_yaml(body) + gap + metadata + "\n" + tracking).encode("utf-8")


def source_trace(file, source=None, observed=None, evidence=None):
    source = source or {}
    trace = {
        "file": str(file),
        "upstream_commit_date": source.get("upstream_commit_date"),
        "retrieved": source.get("retrieved"),
    }
    if source.get("commit"):
        trace["commit"] = source["commit"]
    if observed:
        trace["observed"] = observed
    if evidence:
        trace["evidence"] = evidence
    return trace


def ranked_serving(candidates):
    def rank(candidate):
        source = candidate["source"]
        return (
            -SERVING_SIGNALS.index(candidate["signal"]),
            source.get("observed") or source["upstream_commit_date"] or "",
            source["retrieved"] or "",
        )

    return sorted(candidates, key=rank, reverse=True)


def serving_reports(root, entries, configured, alternatives=None):
    reports = {}
    for entry, armada in entries.items():
        relative = entry.relative_to(root)
        hf = read_yaml(entry / "huggingface.yaml", entry)
        research = armada.get("research", {})
        candidates = {}

        def record(settings, signal, trace, citations=None):
            for field in SERVING_FIELDS:
                if field in settings:
                    source = trace | {"evidence": citations[field]} if citations else trace
                    candidates.setdefault(field, []).append({
                        "value": settings[field], "signal": signal, "source": source,
                    })

        recipe = configured.get(entry)
        if recipe:
            file = relative / "vllm" / f"{recipe['snapshot_date']}.yaml"
            settings = recipe["recommendations"].copy()
            citations = recipe["recommendation_sources"]
            if "maxPositionEmbeddings" in settings:
                position = {"maxPositionEmbeddings": settings.pop("maxPositionEmbeddings")}
                checkpoint = {"commit": hf["revision"], "retrieved": hf["copied"]}
                record(
                    position, "checkpoint config", source_trace(relative / "huggingface.yaml", checkpoint), citations,
                )
            record(
                settings, "recipe", source_trace(file, recipe["source"]), citations,
            )
            for launch in recipe["launched_on"]:
                record(
                    launch.get("settings", {}), "exact checkpoint launch test",
                    source_trace(file, recipe["source"], observed=launch.get("date"), evidence=launch["source"]),
                )

        launch = research.get("launchEvidence", {})
        prefix = launch.get("checkpointRevisionPrefix")
        if prefix and hf["revision"].startswith(prefix):
            tested = dict(launch.get("parsers", {}))
            for key in ("maxPositionEmbeddings", "flags"):
                if key in launch:
                    tested[key] = launch[key]
            if "gpuCount" in launch:
                tested["recommendedGpus"] = {"count": launch["gpuCount"], "gpu": launch.get("gpuType")}
            record(
                tested, "exact checkpoint launch test",
                source_trace(relative / "armada.yaml", observed=launch.get("date")),
            )

        for findings in (armada.get("parserSuggestions", {}), research.get("parserConflicts", {})):
            for field, results in findings.items():
                for finding in results:
                    signal = finding["signal"]
                    record(
                        {field: finding["value"]}, "recipe" if signal == "vLLM recipe" else signal,
                        source_trace(
                            finding.get("table") or relative / "armada.yaml",
                            observed=finding.get("date"), evidence=finding.get("source"),
                        ),
                    )
        for settings, trace in (alternatives or {}).get(entry, ()):
            record(settings, "recipe", trace)
        reports[entry] = {field: ranked_serving(values) for field, values in candidates.items()}
    return reports


def print_serving_coverage(reports):
    print("\nServing evidence (ranked within each setting):")
    for entry, settings in reports.items():
        for field, candidates in settings.items():
            winner = candidates[0]
            for candidate in candidates:
                status = "selected" if candidate is winner else "agrees" if candidate["value"] == winner["value"] else "conflict"
                description = f"{status} {candidate['value']!r} ({candidate['signal']})"
                print_serving_setting(entry, field, description, candidate["source"])


def print_v1_coverage(root, entries, configured):
    print("\nBridge v1 serving input files:")
    for entry, recipe in configured.items():
        armada = entries[entry]
        if armada.get("status") == "draft":
            continue
        hf = read_yaml(entry / "huggingface.yaml", entry)
        for field, source in v1_serving_sources(root, entry, armada, recipe, hf).items():
            print_serving_setting(entry, field, "input", source)


def print_serving_setting(entry, field, description, trace):
    dates = f"upstream {trace['upstream_commit_date'] or 'unknown'}, retrieved {trace['retrieved'] or 'unknown'}"
    if trace.get("observed"):
        dates += f", observed {trace['observed']}"
    if trace.get("evidence"):
        dates += f", {trace['evidence']}"
    print(f"  {entry.parent.name}/{entry.name} {field}: {description} from {trace['file']} ({dates})")


def v1_serving_sources(root, entry, armada, recipe, hf):
    path = entry.relative_to(root)
    recipe_file = path / "vllm" / f"{recipe['snapshot_date']}.yaml"
    recipe_source = source_trace(recipe_file, recipe["source"])
    hf_source = source_trace(path / "huggingface.yaml", {"retrieved": hf["copied"], "commit": hf["revision"]})
    catalog_source = source_trace(path / "armada.yaml")
    research = armada["research"]
    launch = research.get("launchEvidence", {})
    overrides = research.get("parserOverrides", {})
    context_source = hf_source if recipe["serve"].get("contextSource", "checkpoint") == "checkpoint" else recipe_source
    result = {
        "maxPositionEmbeddings": context_source,
        "resourceRequirements": catalog_source,
        "flags": recipe_source,
    }
    for field in PARSER_FLAGS.values():
        if field in overrides:
            observed = launch.get("date") if launch.get("parsers", {}).get(field) == overrides[field] else None
            result[field] = source_trace(path / "armada.yaml", observed=observed)
        else:
            result[field] = recipe_source
    return result


def v1_serving_trace(root, entry, armada, recipe, hf, upstream, body):
    sources = v1_serving_sources(root, entry, armada, recipe, hf)
    values = body["config"] | {"resourceRequirements": body["resourceRequirements"]}
    args = recipe_args(upstream, recipe.get("variant"), hf["repo"])
    if args:
        values["flags"] = args
    return {field: {"value": value, "source": sources[field]} for field, value in values.items()}


def provenance_text(root, entry, armada, recipe, body, identity_sources, evidence, hf, upstream):
    """Record field sources, with a shared source for each uniform subtree."""
    sources = {"modelId": "huggingface.repo"}
    sources.update((field, f"armada.catalog.{field}") for field in (*CATALOG_FIELDS, "logoUrl", "modelProvider"))
    sources.update(identity_sources)
    license_source = "huggingface.license"
    if "licenseOverride" in armada["catalog"]:
        license_source = "armada.catalog.licenseOverride.value"
    context_sources = {
        "checkpoint": "huggingface.content",
        "recipeContextLength": "vllm.recipe.model.context_length",
        "recipeMaxModelLen": "vllm.recipe.model.base_args (--max-model-len)",
    }
    sources.update({
        "repoUrl": "huggingface.repo",
        "provider": "builder constant",
        "source.type": "builder constant",
        "source.revision": "huggingface.revision",
        "source.version": "builder constant",
        "source.repository": "huggingface.repo",
        "source.requiresAuth": "huggingface.requiresAuth",
        "source.license": license_source,
        "source.containerImage": "builder constant",
        "source.apiEndpoint": "builder constant",
        "resourceRequirements": "armada.catalog.resourceRequirements",
        "dType": "vllm.serve.dType",
        "config.maxPositionEmbeddings": context_sources[recipe["serve"].get("contextSource", "checkpoint")],
    })
    research = armada["research"]
    for field in PARSER_FLAGS.values():
        if field in body["config"]:
            sources[f"config.{field}"] = (
                f"armada.research.parserOverrides.{field}"
                if field in research.get("parserOverrides", {}) else "vllm.recipe parser flags"
            )
    for field in ("makerCountry", "makerRegion", "sovereignAligned", "sovereignReason"):
        sources[f"metadata.{field}"] = f"armada.research.{field}"
    if "securityScan" in armada["catalog"]:
        sources["metadata.securityScan"] = "armada.catalog.securityScan"
    sources.update({
        "metadata.hfConfig.source": "builder constant",
        "metadata.hfConfig.repo": "huggingface.repo",
        "metadata.hfConfig.revision": "huggingface.revision",
        "metadata.hfConfig.file": "builder constant",
        "metadata.hfConfig.url": "huggingface.repo and huggingface.revision",
        "metadata.hfConfig.copied": "huggingface.copied",
        "metadata.hfConfig.weightsBytes": "huggingface.weightsBytes",
        "metadata.hfConfig.content": "huggingface.content",
        "metadata.vllmRecipe.source": "vllm.source.repo",
        "metadata.vllmRecipe.version": "v1 recipe reference",
        "metadata.vllmRecipe.path": "vllm.path",
        "metadata.vllmRecipe.url": "v1 recipe reference",
        "metadata.vllmRecipe.copied": "armada.v1Format.recipeCopied",
        "metadata.vllmRecipe.recipe": "vllm recipe pinned by vllm.sha256",
        "tracking": "armada.catalog.tracking",
    })
    if "recipeNote" in research:
        sources["metadata.vllmRecipe.note"] = "armada.research.recipeNote"
    relative = entry.relative_to(root)
    inputs = {
        "huggingface": str(relative / "huggingface.yaml"),
        "armada": str(relative / "armada.yaml"),
        "vllm": str(relative / "vllm" / f"{recipe['snapshot_date']}.yaml"),
    }
    return dump_yaml({
        "inputs": inputs,
        "fieldSources": sources,
        "v1Serving": v1_serving_trace(root, entry, armada, recipe, hf, upstream, body),
        "servingEvidence": evidence,
    }).encode("utf-8")


def load_entries(root, organizations):
    entries = {}
    filenames = {}
    providers = {}
    for entry in iter_model_dirs(root):
        manifest = entry / "armada.yaml"
        if not path_within(manifest, entry).exists() and not manifest.is_symlink():
            continue  # Model intake writes armada.yaml after the other sources.
        armada = read_yaml(manifest, entry)
        hf = read_yaml(entry / "huggingface.yaml", entry)
        if model_dir(root, hf.get("repo")) != entry:
            raise ValueError(f"{entry}: folder must match the lowercased Hugging Face repo {hf['repo']!r}")
        filename = catalog_filename(armada.get("catalog_filename")).lower()
        if filename in filenames:
            raise ValueError(f"{entry}: catalog_filename {filename!r} is also used by {filenames[filename]}")
        filenames[filename] = entry
        if armada.get("status", "ready") not in ("ready", "draft"):
            raise ValueError(f"{entry}: status must be ready or draft")
        if type(armada.get("research_required", False)) is not bool:
            raise ValueError(f"{entry}: research_required must be a boolean")
        releases = armada.get("targeted_releases", [])
        check_string_list(releases, f"{entry}: targeted_releases")
        if any(not RELEASE.fullmatch(release) for release in releases):
            raise ValueError(f"{entry}: targeted_releases must contain vLLM release names such as {V1_RECIPE_RELEASE}")
        snapshots = armada.get("targeted_snapshots", [])
        check_string_list(snapshots, f"{entry}: targeted_snapshots")
        for snapshot in snapshots:
            calendar_date(snapshot, f"{entry}: targeted snapshot")
        try:
            runtimes = armada.get("runtimes", {})
            fields(runtimes, (), ("vllm", "sglang", "nim"))
            for runtime, settings in runtimes.items():
                fields(settings, ("active",))
                active = settings["active"]
                if runtime == "nim":
                    if not isinstance(active, str) or not NIM_TAG.fullmatch(active):
                        raise ValueError("runtimes.nim.active must be a numbered NIM image tag")
                else:
                    calendar_date(active, f"runtimes.{runtime}.active")
        except ValueError as exc:
            raise ValueError(f"{manifest.relative_to(root)}: {exc}") from exc
        entries[entry] = armada
        providers[entry] = hf["repo"]
    if not entries:
        raise ValueError(f"no catalog model sources in {root / 'models'}")
    for entry, armada in entries.items():
        if "base_model" in armada:
            base = armada["base_model"]
            if not isinstance(base, str) or not HF_REPO.fullmatch(base):
                raise ValueError(f"{entry}: base_model must be a Hugging Face organization/model")
            base_dir = model_dir(root, base)
            if base_dir not in entries or base_dir == entry:
                raise ValueError(f"{entry}: base_model {base!r} must name another model in the catalog")
            bases = [base]
        else:
            bases = armada.get("research", {}).get("checkpointSignature", {}).get("baseModels", [])
        check_string_list(bases, f"{entry}: checkpointSignature.baseModels")
        _, providers[entry] = attribution(organizations, providers[entry], bases)
    return entries, providers


def runtime_coverage(root, entries, coverage, check):
    rows = {}
    recommendations = {}
    for entry, armada in entries.items():
        hf = read_yaml(entry / "huggingface.yaml", entry)
        ids = source_ids(hf)
        runtimes = {"sglang": [], "nim": []}
        recommendations[entry] = []
        for runtime, cache, extension in (
            ("sglang", SGLANG_CACHE, ""),
            ("nim", NIM_CACHE, ".json"),
        ):
            directory, manifest = runtime_active_file(root, entry, armada, runtime)
            if manifest is None:
                continue
            file = manifest.relative_to(root)
            try:
                pin = read_yaml(manifest, directory)
                version = manifest.stem
                if runtime == "sglang":
                    sources = validate_sglang_pin(pin, version, ids["huggingface"])
                    evidence = f"{pin['sources']['command']['path']}@{pin['source']['commit']}"
                else:
                    sources = validate_nim_pin(pin, version, ids.get("ngc_nim"))
                    evidence = pin.get("profileSourceUrl", pin["sourceUrl"])
                    if pin.get("sharedExperimental"):
                        version += " (shared experimental)"
                    backends = {
                        choice["inferenceBackend"] or "backend absent" for choice in pin["serve"]["choices"]
                    }
                    version += f" ({', '.join(sorted(backends))})"
                if not coverage:
                    for url, digest in sources:
                        cached = root / cache / f"{digest}{extension}"
                        read_pinned_source(url, digest, cached, f"{runtime} source")
                if check:
                    warn_stale_source(pin["source"], file)
                trace = source_trace(file, pin["source"], evidence=evidence)
                recommendations[entry].extend((settings, trace) for settings in runtime_recommendations(runtime, pin))
                runtimes[runtime].append(version)
                if coverage:
                    runtimes[runtime].extend(
                        f"{path.stem} (inactive)" for path in sorted(directory.glob("*.yaml")) if path != manifest
                    )
            except (ValueError, OSError, yaml.YAMLError) as exc:
                raise ValueError(f"{file}: {exc}") from exc
        rows[entry] = runtimes
    return rows, recommendations


def runtime_recommendations(runtime, pin):
    choices = pin["serve"]["choices"]
    if runtime == "nim":
        profiles = []
        for choice in choices:
            if "gpu" in choice:
                count = choice["tensorParallelSize"] * choice.get("pipelineParallelSize", 1)
                profile = {"gpu": choice["gpu"], "count": count}
                if profile not in profiles:
                    profiles.append(profile)
        if profiles:
            yield {"recommendedGpus": profiles}
        return

    for choice in choices:
        settings = {field: choice[field] for field in PARSER_FLAGS.values()}
        if "gpu" in choice or "tensorParallelSize" in choice:
            settings["recommendedGpus"] = {"gpu": choice.get("gpu"), "count": choice.get("tensorParallelSize")}
        command = shlex.split(choice["command"])
        flags_at = next((idx for idx, word in enumerate(command) if word.startswith("--")), len(command))
        flags = command[flags_at:]
        if flags:
            settings["flags"] = flags
        context = argument_values(flags, ("--context-length",)).get("--context-length")
        if context and context.isdecimal() and int(context) > 0:
            settings["recipeContextLength"] = int(context)
        yield settings


def read_vllm_pin(directory, manifest):
    calendar_date(manifest.stem, "vLLM filename")
    pin = read_yaml(manifest, directory)
    if "unsupported" in pin:
        fields(pin, ("unsupported", "reason"))
        reason = pin["reason"]
        if pin["unsupported"] is not True or not isinstance(reason, str) or not reason.strip():
            raise ValueError("an unsupported snapshot requires unsupported: true and a nonempty reason")
    else:
        validate_recipe_pin(pin, manifest.stem)
    return pin


def runtime_active_file(root, entry, armada, runtime):
    directory = source_directory(entry / runtime, entry)
    active = armada.get("runtimes", {}).get(runtime)
    if active is None:
        if any(directory.glob("*.yaml")):
            manifest = (entry / "armada.yaml").relative_to(root)
            raise ValueError(f"{manifest}: missing runtimes.{runtime}.active")
        return directory, None
    manifest = directory / f"{active['active']}.yaml"
    if not path_within(manifest, directory).is_file():
        raise ValueError(f"{manifest.relative_to(root)}: missing active {runtime} file")
    return directory, manifest


def snapshot_coverage(root, entries, snapshot, coverage=False, check=False):
    configured = {}
    unsupported = {}
    missing = {}
    research = []
    history = {}
    for entry, armada in entries.items():
        if armada.get("research_required"):
            research.append(entry)
            continue
        directory, active = runtime_active_file(root, entry, armada, "vllm")
        files = sorted(directory.glob("*.yaml")) if coverage else ([active] if active else [])
        pins = {}
        for manifest in files:
            try:
                pin = read_vllm_pin(directory, manifest)
                if check and "source" in pin:
                    warn_stale_source(pin["source"], manifest.relative_to(root))
                pins[manifest.stem] = pin
            except (ValueError, OSError, yaml.YAMLError) as exc:
                raise ValueError(f"{manifest.relative_to(root)}: {exc}") from exc
        if coverage and active:
            newer = [date for date in pins if date > active.stem]
            if newer:
                history[entry] = (active.stem, newer, pins[active.stem], pins[newer[-1]])
        selected = pins.get(snapshot or (active.stem if active else None))
        targeted = (
            snapshot in armada.get("targeted_snapshots", ()) if snapshot
            else V1_RECIPE_RELEASE in armada.get("targeted_releases", ())
        )
        if selected is None:
            missing[entry] = targeted
        elif "unsupported" in selected:
            unsupported[entry] = selected["reason"].strip()
        else:
            configured[entry] = selected
    return configured, unsupported, missing, research, history


SNAPSHOT_DIFF_FIELDS = {
    "min_vllm_version", "nightly_required", "docker_image", "hardware", "supported_hardware",
    "base_args", "args", "extra_args",
}


def snapshot_fields(mapping, prefix="", include=False):
    projected = {}
    for key, value in mapping.items():
        field = f"{prefix}{key}"
        selected = include or key in SNAPSHOT_DIFF_FIELDS
        if isinstance(value, dict):
            projected.update(snapshot_fields(value, f"{field}.", selected))
        elif selected:
            projected[field] = value
    return projected


def snapshot_field_change(before, after):
    if isinstance(before, list) and isinstance(after, list):
        old = [repr(item) for item in before]
        new = [repr(item) for item in after]
        changes = []
        for operation, start, stop, first, last in SequenceMatcher(None, old, new, autojunk=False).get_opcodes():
            if operation != "equal":
                changes.extend(f"-{item}" for item in old[start:stop])
                changes.extend(f"+{item}" for item in new[first:last])
        return " ".join(changes)
    return f"{before!r} -> {after!r}"


def print_snapshot_history(history):
    print(f"\nInactive newer vLLM snapshots ({len(history)}):")
    for entry, (active, newer, before, after) in history.items():
        print(f"  {entry.parent.name}/{entry.name}: active {active}; inactive {', '.join(newer)}")
        if "unsupported" in before or "unsupported" in after:
            old, new = (pin.get("reason", "configured") for pin in (before, after))
            print(f"    support: {old} -> {new}")
            continue
        old = snapshot_fields(before["upstream"])
        new = snapshot_fields(after["upstream"])
        changes = [field for field in sorted(old.keys() | new.keys()) if old.get(field) != new.get(field)]
        for field in changes:
            print(f"    {field}: {snapshot_field_change(old.get(field), new.get(field))}")
        if not changes:
            print("    No changes to version floors, nightly requirements, Docker images, hardware, or serve flags.")


def print_coverage(snapshot, configured, unsupported, missing, research, runtimes):
    def label(entry):
        return f"{entry.parent.name}/{entry.name}"

    print(f"vLLM snapshot {snapshot}" if snapshot else "Active vLLM snapshots")
    print(f"Configured ({len(configured)}):")
    for entry in configured:
        print(f"  {label(entry)}")
    print(f"Unsupported ({len(unsupported)}):")
    for entry, reason in unsupported.items():
        print(f"  {label(entry)}: {reason}")
    print(f"Missing ({len(missing)}):")
    for entry, targeted in missing.items():
        print(f"  {label(entry)} ({'targeted' if targeted else 'optional'})")
    print(f"Research required ({len(research)}):")
    for entry in research:
        print(f"  {label(entry)}: new architecture, needs research")

    vllm = (
        dict.fromkeys(configured, "configured")
        | dict.fromkeys(unsupported, "unsupported")
        | {entry: "missing (targeted)" if targeted else "missing (optional)" for entry, targeted in missing.items()}
        | dict.fromkeys(research, "research required")
    )
    print("\n| Model | vllm | sglang | nim |")
    print("| --- | --- | --- | --- |")
    for entry, pins in runtimes.items():
        sglang = ", ".join(pins["sglang"]) or "missing"
        nim = ", ".join(pins["nim"]) or "missing"
        print(f"| {label(entry)} | {vllm[entry]} | {sglang} | {nim} |")

def build_catalog(root, entries, configured, providers, write_provenance, evidence):
    result = {}
    traces = {}
    for entry, recipe in configured.items():
        armada = entries[entry]
        if armada.get("status") == "draft":
            continue
        try:
            hf, hf_content = read_yaml(entry / "huggingface.yaml", entry, "content")
            upstream, recipe_content = read_recipe(recipe, root / RECIPE_CACHE, recipe["source"]["commit"])
            if recipe["upstream"] != recipe_version_fields(upstream):
                raise ValueError("upstream version fields differ from the pinned vLLM recipe")
            settings, sources = recipe_recommendations(
                upstream, recipe.get("variant"), hf["repo"], hf["content"], recipe["path"], recipe["source"]["commit"],
            )
            if recipe["recommendations"] != settings or recipe["recommendation_sources"] != sources:
                raise ValueError("recommendations or their sources differ from the pinned vLLM recipe and checkpoint")
            identity, identity_sources = catalog_attribution(armada, providers[entry])
            body = build_model(hf, armada, recipe, upstream, identity)
            result[root / "models/v1" / armada["catalog_filename"]] = yaml_text(
                body, hf, hf_content, armada, recipe, recipe_content,
            )
            if write_provenance:
                traces[entry / "provenance" / f"{recipe['snapshot_date']}.yaml"] = provenance_text(
                    root, entry, armada, recipe, body, identity_sources, evidence[entry], hf, upstream,
                )
        except (KeyError, TypeError, ValueError, OSError, yaml.YAMLError) as exc:
            raise ValueError(f"{entry.relative_to(root)}: {exc}") from exc
    return result, traces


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
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="compare with existing output without writing")
    mode.add_argument("--coverage", action="store_true", help="list local runtime coverage without fetching")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--snapshot", help="inspect a particular snapshot date with --coverage")
    selection.add_argument("--release", choices=(V1_RECIPE_RELEASE,), help="legacy alias for active snapshots")
    parser.add_argument("--provenance", action="store_true", help="with --check, compare per-entry source maps")
    args = parser.parse_args(argv)
    snapshot = args.snapshot
    if snapshot is not None:
        try:
            calendar_date(snapshot, "--snapshot")
        except ValueError as exc:
            parser.error(str(exc))
        if not args.coverage:
            parser.error("--snapshot requires --coverage")
    if args.coverage and args.provenance:
        parser.error("--provenance requires a build or --check")

    try:
        root = Path(root).resolve()
        models = root / "models"
        entries, providers = load_entries(root, read_organizations(root))
        configured, unsupported, missing, research, history = snapshot_coverage(
            root, entries, snapshot, coverage=args.coverage, check=args.check,
        )
        runtimes, alternatives = runtime_coverage(root, entries, coverage=args.coverage, check=args.check)
        write_provenance = not args.check or args.provenance
        evidence = serving_reports(root, entries, configured, alternatives) if write_provenance or args.coverage else {}
        if args.coverage:
            print_coverage(snapshot, configured, unsupported, missing, research, runtimes)
            print_snapshot_history(history)
            print_serving_coverage(evidence)
            if snapshot is None:
                print_v1_coverage(root, entries, configured)
            return int(any(missing.values()))
        if research:
            paths = ", ".join(str(entry.relative_to(root)) for entry in research)
            raise ValueError(f"cannot publish {paths}: new architecture, needs research")
        if any(missing.values()):
            paths = [
                str(entry.relative_to(root) / "armada.yaml")
                for entry, targeted in missing.items() if targeted
            ]
            raise ValueError("missing runtimes.vllm.active for targeted entries: " + ", ".join(paths))
        generated, traces = build_catalog(root, entries, configured, providers, write_provenance, evidence)
        output = models / "v1"
        path_within(output, models)
        existing = {
            path for path in output.rglob("*")
            if path.suffix.lower() in (".yaml", ".yml") and path_within(path, output).is_file()
        }
        stale = existing - generated.keys()
        if write_provenance:
            for entry in entries:
                directory = source_directory(entry / "provenance", entry)
                # The former optional release-named maps can remain in an existing checkout.
                for path in directory.glob("[0-9][0-9][0-9][0-9]-*.yaml"):
                    if path not in traces and path_within(path, directory).is_file():
                        stale.add(path)
        for path in sorted(stale):
            print(f"stale output: {path.relative_to(root)}")
        destinations = {path: output for path in generated}
        destinations.update((path, path.parent) for path in traces)
        expected = generated | traces
        drift = {}
        for path, content in expected.items():
            resolved = path_within(path, destinations[path])
            try:
                matches = resolved.read_bytes() == content
            except FileNotFoundError:
                drift[path] = "missing"
            else:
                if not matches:
                    drift[path] = "changed"
        if args.check:
            for path, change in drift.items():
                print(f"{change} output: {path.relative_to(root)}")
            if drift or stale:
                command = "tools/build --provenance" if args.provenance else "tools/build"
                print(f"Rebuild with {command} and remove any stale output.")
                return 1
        elif stale:
            print("Remove stale output before rebuilding.")
        else:
            for path in drift:
                write_file(path, expected[path], destinations[path])
        if stale:
            return 1
    except (KeyError, TypeError, ValueError, OSError, yaml.YAMLError) as exc:
        parser.exit(1, f"{exc}\n")

    print(f"{'Checked' if args.check else 'Built'} {len(generated)} models.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
