#!/usr/bin/env python3
"""Build the Bridge v1 model files from per-model sources."""

import argparse
from datetime import date
from hashlib import sha256
from http.client import HTTPException
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from textwrap import indent
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, build_opener

import yaml

ROOT = Path(__file__).resolve().parents[1]
VLLM_VERSION = "v0.34.0"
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


def validate_recipe_pin(pin, release):
    fields(pin, ("version", "repo", "commit", "path", "sha256", "serve"), ("variant",))
    if pin["repo"] != VLLM_REPO or pin["version"] != release:
        raise ValueError(f"expected recipe repository {VLLM_REPO} and version {release}")
    recipe_url(pin["commit"], pin["path"])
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


def read_recipe(pin, cache):
    digest = pin["sha256"]
    url = recipe_url(pin["commit"], pin["path"])
    raw = read_pinned_source(url, digest, cache / f"{digest}.yaml", "vLLM recipe")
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
    fields(pin, ("version", "repo", "commit", "path", "sha256", "sources", "serve"))
    if not RELEASE.fullmatch(version):
        if not re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", version):
            raise ValueError("SGLang filename must use a release or a YYYY-MM-DD snapshot date")
        date.fromisoformat(version)
    if pin["repo"] != SGLANG_REPO or pin["version"] != version:
        raise ValueError(f"expected SGLang repository {SGLANG_REPO} and version {version}")
    commit = pin["commit"]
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
        pin, ("version", "repo", "path", "sourceUrl", "sha256", "serve"),
        ("sharedExperimental", "profileSourceUrl"),
    )
    shared = pin.get("sharedExperimental", False)
    if type(shared) is not bool or ("profileSourceUrl" in pin) != shared:
        raise ValueError("shared experimental NIMs require a profileSourceUrl")
    if not NIM_TAG.fullmatch(version) or pin["version"] != version:
        raise ValueError("NIM version must match the filename and use a numbered container tag")
    if not ngc_nim_id(ngc_id) or pin["repo"] != f"nvcr.io/{ngc_id}":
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
            "v1Notes", "targeted_releases", "base_model", "baseModelReview", "status", "parserSuggestions",
            "architectureReview", "research_required",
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


def yaml_text(body, hf, hf_content, armada, recipe, recipe_content):
    notes = armada.get("v1Notes", "")
    comments = "".join(f"#{' ' + line if line else ''}\n" for line in notes.splitlines())
    gap = "" if armada["v1Format"].get("compactMetadata") else "\n"
    tracking = dump_yaml({"tracking": armada["catalog"]["tracking"]})
    metadata = metadata_text(hf, hf_content, armada, recipe, recipe_content)
    return (comments + dump_yaml(body) + gap + metadata + "\n" + tracking).encode("utf-8")


def provenance_text(root, entry, armada, recipe, body, identity_sources):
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
        "metadata.vllmRecipe.source": "vllm.repo",
        "metadata.vllmRecipe.version": "vllm.version",
        "metadata.vllmRecipe.path": "vllm.path",
        "metadata.vllmRecipe.url": "vllm.repo, vllm.version and vllm.path",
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
        "vllm": str(relative / "vllm" / f"{recipe['version']}.yaml"),
    }
    return dump_yaml({"inputs": inputs, "fieldSources": sources}).encode("utf-8")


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
            raise ValueError(f"{entry}: targeted_releases must contain vLLM release names such as {VLLM_VERSION}")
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


def runtime_coverage(root, entries, verify_sources):
    coverage = {}
    for entry in entries:
        hf = read_yaml(entry / "huggingface.yaml", entry)
        ids = source_ids(hf)
        runtimes = {"sglang": [], "nim": []}
        for runtime, cache, extension in (
            ("sglang", SGLANG_CACHE, ""),
            ("nim", NIM_CACHE, ".json"),
        ):
            directory = source_directory(entry / runtime, entry)
            for manifest in sorted(directory.glob("*.yaml")):
                try:
                    pin = read_yaml(manifest, directory)
                    version = manifest.stem
                    if runtime == "sglang":
                        sources = validate_sglang_pin(pin, version, ids["huggingface"])
                    else:
                        sources = validate_nim_pin(pin, version, ids.get("ngc_nim"))
                        if pin.get("sharedExperimental"):
                            version += " (shared experimental)"
                        backends = {
                            choice["inferenceBackend"] or "backend absent" for choice in pin["serve"]["choices"]
                        }
                        version += f" ({', '.join(sorted(backends))})"
                    if verify_sources:
                        for url, digest in sources:
                            cached = root / cache / f"{digest}{extension}"
                            read_pinned_source(url, digest, cached, f"{runtime} source")
                    runtimes[runtime].append(version)
                except (ValueError, OSError, yaml.YAMLError) as exc:
                    raise ValueError(f"{manifest.relative_to(root)}: {exc}") from exc
        coverage[entry] = runtimes
    return coverage


def release_coverage(entries, release):
    configured = {}
    unsupported = {}
    missing = {}
    research = []
    for entry, armada in entries.items():
        if armada.get("research_required"):
            research.append(entry)
            continue
        manifest = entry / "vllm" / f"{release}.yaml"
        if not path_within(manifest, manifest.parent).exists():
            missing[entry] = release in armada.get("targeted_releases", [])
            continue
        try:
            pin = read_yaml(manifest, manifest.parent)
            if "unsupported" in pin:
                fields(pin, ("unsupported", "reason"))
                reason = pin["reason"]
                if pin["unsupported"] is not True or not isinstance(reason, str) or not reason.strip():
                    raise ValueError("an unsupported release requires unsupported: true and a nonempty reason")
                unsupported[entry] = reason.strip()
            else:
                validate_recipe_pin(pin, release)
                configured[entry] = pin
        except (ValueError, OSError, yaml.YAMLError) as exc:
            raise ValueError(f"{manifest}: {exc}") from exc
    return configured, unsupported, missing, research


def print_coverage(release, configured, unsupported, missing, research, runtimes):
    def label(entry):
        return f"{entry.parent.name}/{entry.name}"

    print(f"vLLM {release}")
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


def build_catalog(root, entries, configured, providers, provenance):
    result = {}
    traces = {}
    for entry, recipe in configured.items():
        armada = entries[entry]
        if armada.get("status") == "draft":
            continue
        try:
            hf, hf_content = read_yaml(entry / "huggingface.yaml", entry, "content")
            upstream, recipe_content = read_recipe(recipe, root / RECIPE_CACHE)
            identity, identity_sources = catalog_attribution(armada, providers[entry])
            body = build_model(hf, armada, recipe, upstream, identity)
            result[root / "models/v1" / armada["catalog_filename"]] = yaml_text(
                body, hf, hf_content, armada, recipe, recipe_content,
            )
            if provenance:
                traces[entry / "provenance" / f"{VLLM_VERSION}.yaml"] = provenance_text(
                    root, entry, armada, recipe, body, identity_sources,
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
    mode.add_argument("--coverage", action="store_true", help="list local runtime coverage without fetching sources")
    parser.add_argument("--release", default=VLLM_VERSION, help=f"vLLM release for --coverage (default: {VLLM_VERSION})")
    parser.add_argument("--provenance", action="store_true", help="write or check per-entry field source maps")
    args = parser.parse_args(argv)
    if not RELEASE.fullmatch(args.release):
        parser.error(f"expected a vLLM release name such as {VLLM_VERSION}")
    if args.release != VLLM_VERSION and not args.coverage:
        parser.error("--release requires --coverage when selecting a release other than the v1 default")
    if args.coverage and args.provenance:
        parser.error("--provenance requires a build or --check")

    try:
        root = Path(root).resolve()
        models = root / "models"
        entries, providers = load_entries(root, read_organizations(root))
        configured, unsupported, missing, research = release_coverage(entries, args.release)
        runtimes = runtime_coverage(root, entries, verify_sources=not args.coverage)
        if args.coverage:
            print_coverage(args.release, configured, unsupported, missing, research, runtimes)
            return int(any(missing.values()))
        if research:
            paths = ", ".join(str(entry.relative_to(root)) for entry in research)
            raise ValueError(f"cannot publish {paths}: new architecture, needs research")
        if any(missing.values()):
            paths = [
                str(entry.relative_to(root) / "vllm" / f"{VLLM_VERSION}.yaml")
                for entry, targeted in missing.items() if targeted
            ]
            raise ValueError("missing release file for targeted entries: " + ", ".join(paths))
        generated, traces = build_catalog(root, entries, configured, providers, args.provenance)
        output = models / "v1"
        path_within(output, models)
        existing = {
            path for path in output.rglob("*")
            if path.suffix.lower() in (".yaml", ".yml") and path_within(path, output).is_file()
        }
        stale = existing - generated.keys()
        if args.provenance:
            for entry in entries:
                path = entry / "provenance" / f"{VLLM_VERSION}.yaml"
                if path not in traces and path_within(path, path.parent).is_file():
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
    except (ValueError, OSError, yaml.YAMLError) as exc:
        parser.exit(1, f"{exc}\n")

    print(f"{'Checked' if args.check else 'Built'} {len(generated)} models.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
