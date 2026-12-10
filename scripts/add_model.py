#!/usr/bin/env python3
"""Pin a public Hugging Face checkpoint and write a catalog draft for review."""

import argparse
from datetime import datetime, timezone
from hashlib import sha256
from http.client import HTTPException
import json
from pathlib import Path
import re
from shutil import rmtree
from urllib.error import HTTPError
from urllib.parse import urlencode, urlsplit
from urllib.request import Request, build_opener

import yaml

from build_models import (
    HF_REPO, PROVIDER_FIELDS, RESERVED_ORGS, ROOT, VLLM_REPO, NoRedirect, add_checkpoint_position, argument_values,
    attribution, catalog_filename, dump_yaml, fetch_recipe, iter_model_dirs, model_dir,
    path_within, read_organizations, read_yaml, recipe_args, recipe_parsers,
    recipe_recommendations, recipe_url, recipe_version_fields, write_file,
)
from model_knowledge import checkpoint_signature, model_suggestions

HF = "https://huggingface.co"
REVISION = r"[0-9a-f]{40}"
VLLM_MAIN = f"https://api.github.com/repos/{VLLM_REPO}/commits/main"


def hf_url(url):
    parts = urlsplit(url)
    if (parts.scheme, parts.netloc) != ("https", "huggingface.co") or parts.fragment:
        raise ValueError("expected a Hugging Face HTTPS URL")
    return parts


def read_hf(url, accept):
    hf_url(url)
    request = Request(url, headers={"Accept": accept})
    with build_opener(NoRedirect()).open(request, timeout=15) as response:
        return response.read(), response.headers.get("Link", "")


def read_json(url):
    body, links = read_hf(url, "application/json")
    return json.loads(body), links


def model_metadata(repo, revision):
    try:
        model, _ = read_json(f"{HF}/api/models/{repo}/revision/{revision}")
    except HTTPError as exc:
        if exc.code not in (307, 308):
            raise
        # Resolve canonical capitalization through the search API. Ignore Location.
        query = urlencode({"search": repo, "limit": 100})
        results, _ = read_json(f"{HF}/api/models?{query}")
        ids = {
            f"{match['org']}/{match['model']}" for row in results
            if isinstance(row.get("id"), str) and (match := HF_REPO.fullmatch(row["id"]))
            and row["id"].lower() == repo.lower()
        }
        if len(ids) != 1 or repo in ids:
            raise ValueError("use the canonical Hugging Face repo ID as shown on the model page") from exc
        canonical = ids.pop()
        model, _ = read_json(f"{HF}/api/models/{canonical}/revision/{revision}")
    return model


def checkpoint_files(api, revision):
    tree = f"{api}/tree/{revision}"
    page = f"{tree}?recursive=true"
    seen = set()
    files = {}
    while page:
        if hf_url(page).path != urlsplit(tree).path or page in seen:
            raise ValueError("invalid Hugging Face checkpoint tree pagination")
        seen.add(page)
        entries, links = read_json(page)
        files.update((entry["path"], entry["size"]) for entry in entries if entry["type"] == "file")
        next_link = re.search(r'<([^>]+)>;\s*rel="next"', links)
        page = next_link[1] if next_link else None
    return files


def selected_shards(files, raw, load_format):
    root_weights = sorted(name for name in files if "/" not in name and name.endswith(".safetensors"))
    consolidated = [name for name in root_weights if name.startswith("consolidated")]
    if load_format == "auto":
        load_format = "mistral" if consolidated else "hf"
    candidates, index_name = (
        (consolidated, "consolidated.safetensors.index.json") if load_format == "mistral"
        else (root_weights, "model.safetensors.index.json")
    )
    if index_name in files:
        index, _ = read_json(f"{raw}/{index_name}")
        selected = set(index["weight_map"].values())
    elif len(candidates) == 1:
        selected = set(candidates)
    else:
        raise ValueError(f"expected {index_name} or a single unindexed checkpoint")
    if not selected or not selected.issubset(candidates):
        raise ValueError(f"{index_name} names shards outside the selected {load_format} set")
    if any(type(files[name]) is not int or files[name] < 1 for name in selected):
        raise ValueError("checkpoint shard sizes must be positive integers")
    return [files[name] for name in sorted(selected)]


def card_lineage(card):
    value = card.get("base_model")
    lineage = [value] if isinstance(value, str) else value
    if not isinstance(lineage, list):
        return []
    return list(dict.fromkeys(repo for repo in lineage if isinstance(repo, str) and HF_REPO.fullmatch(repo)))


def tokenizer_details(raw, files, tokenizer_mode):
    if "chat_template.jinja" in files:
        template, _ = read_hf(f"{raw}/chat_template.jinja", "text/plain")
        templates = [template.decode("utf-8")]
    elif "tokenizer_config.json" in files:
        tokenizer, _ = read_json(f"{raw}/tokenizer_config.json")
        template = tokenizer.get("chat_template")
        if isinstance(template, list):
            templates = [
                row["template"] for row in template
                if isinstance(row, dict) and row.get("name") in ("default", "tool_use")
                and isinstance(row.get("template"), str)
            ]
        else:
            templates = [template] if isinstance(template, str) else []
    else:
        templates = []

    # A repo may ship both a native Mistral tokenizer and HF-serialized files.
    if tokenizer_mode in ("hf", "slow"):
        tokenizer_format = "huggingface"
    elif tokenizer_mode == "mistral" or (
        "params.json" in files and any(name in files for name in ("tekken.json", "tokenizer.model.v3"))
    ):
        tokenizer_format = "mistral"
    elif {"tokenizer_config.json", "tokenizer.json", "tokenizer.model"}.intersection(files):
        tokenizer_format = "huggingface"
    else:
        tokenizer_format = None
    return templates, tokenizer_format


def fetch_checkpoint(repo, revision, load_format, tokenizer_mode, copied, organizations):
    model = model_metadata(repo, revision or "main")
    sha = model["sha"]
    sha_match = re.fullmatch(REVISION, sha) if isinstance(sha, str) else None
    if sha_match is None or (revision and sha_match[0] != revision):
        raise ValueError("Hugging Face did not return the requested full commit SHA")
    pinned = sha_match[0]
    model_id = model["id"]
    repo_match = HF_REPO.fullmatch(model_id) if isinstance(model_id, str) else None
    if repo_match is None or model_id.lower() != repo.lower():
        raise ValueError("Hugging Face did not return the requested model")
    model_id = f"{repo_match['org']}/{repo_match['model']}"
    if model["private"]:
        raise ValueError("only public Hugging Face repositories are supported")

    card = model.get("cardData") or {}
    license_id = card.get("license")
    if license_id == "other":
        license_id = card.get("license_name") or license_id
    if not isinstance(license_id, str) or not license_id:
        raise ValueError("Hugging Face model card has no license")

    lineage = card_lineage(card)
    publisher, providers = attribution(organizations, model_id, lineage)
    raw = f"{HF}/{model_id}/raw/{pinned}"
    config, _ = read_json(f"{raw}/config.json")
    if not isinstance(config, dict):
        raise ValueError("expected a checkpoint config.json mapping")
    files = checkpoint_files(f"{HF}/api/models/{model_id}", pinned)
    shards = selected_shards(files, raw, load_format)
    templates, tokenizer_format = tokenizer_details(raw, files, tokenizer_mode)
    signature = checkpoint_signature(config, templates, tokenizer_format, lineage)
    snapshot = {
        "repo": model_id,
        "ids": {"huggingface": model_id},
        "revision": pinned,
        "license": license_id,
        "requiresAuth": bool(model["gated"]),
        "copied": copied,
        "weightsBytes": sum(shards),
        "safetensorsFiles": len(shards),
        "checkpointPublisher": publisher["modelProvider"],
        "content": config,
    }
    precision_tags = {
        tag.upper() for tag in model.get("tags", ())
        if isinstance(tag, str) and re.fullmatch(r"(?:fp|int)[48]|nvfp4|mxfp4", tag, re.IGNORECASE)
    }
    variant_label = next(iter(precision_tags)) if len(precision_tags) == 1 else "checkpoint"
    return snapshot, signature, providers, variant_label


def recipe_pin(repo, path, variant):
    snapshot = json.loads(fetch_recipe(VLLM_MAIN))
    commit = snapshot["sha"]
    commit_date = datetime.fromisoformat(snapshot["commit"]["committer"]["date"]).date().isoformat()
    raw = fetch_recipe(recipe_url(commit, path))
    retrieved = datetime.now(timezone.utc).date().isoformat()
    upstream = yaml.safe_load(raw)
    if not isinstance(upstream, dict):
        raise ValueError("expected the vLLM recipe to be a YAML mapping")
    parsers = recipe_parsers(upstream, variant, repo)
    args = recipe_args(upstream, variant, repo)
    load_flag = "--load-format"
    normalized = [
        arg.replace("--load_format", load_flag, 1) if arg.split("=", 1)[0] == "--load_format" else arg
        for arg in args
    ]
    options = argument_values(normalized, (load_flag, "--tokenizer-mode"))
    value = options.get(load_flag, "auto")
    load_format = {"auto": "auto", "mistral": "mistral", "hf": "hf", "safetensors": "hf", "fastsafetensors": "hf"}
    if value not in load_format:
        raise ValueError("unsupported recipe load format")
    recommendations, sources = recipe_recommendations(upstream, variant, repo, {}, path, commit)
    pin = {
        "snapshot_date": retrieved,
        "source": {
            "repo": VLLM_REPO,
            "commit": commit,
            "upstream_commit_date": commit_date,
            "retrieved": retrieved,
        },
        "path": path,
        "sha256": sha256(raw).hexdigest(),
        "upstream": recipe_version_fields(upstream),
        "launched_on": [],
        "recommendations": recommendations,
        "recommendation_sources": sources,
        "serve": {"dType": ["auto"]},
    }
    if variant is not None:
        pin["variant"] = variant
    return pin, load_format[value], options.get("--tokenizer-mode"), parsers


def draft_source(copied, filename, signature, suggestions, base_review, identity):
    draft = {
        "catalog_filename": filename,
        "status": "draft",
        "catalog": {
            "name": None,
            "description": None,
            "type": "text-generation",
            "version": "1.0.0",
            "tags": [],
            **{field: identity[field] for field in PROVIDER_FIELDS if field in identity},
            "resourceRequirements": {"minRequiredRamInGb": None},
            "tracking": {"status": "in-progress"},
        },
        "research": {
            "makerCountry": None,
            "makerRegion": None,
            "sovereignAligned": None,
            "sovereignReason": None,
            "parserOverrides": {},
            "checkpointSignature": signature,
            "architectureSuggestions": suggestions["architectureSuggestions"],
            "siblingLaunches": suggestions["siblingLaunches"],
            "parserConflicts": suggestions["parserConflicts"],
        },
        "v1Format": {"recipeCopied": copied},
        "parserSuggestions": suggestions["parserSuggestions"],
    }
    if suggestions["unknownArchitectures"] or not signature["architectures"]:
        draft["research_required"] = True
        draft["architectureReview"] = {
            "status": "new architecture, needs research",
            "unknown": suggestions["unknownArchitectures"],
        }
    draft.update(base_review)
    return draft


def base_model_review(root, repo, lineage):
    existing = []
    missing = []
    for base, declared in {value.lower(): value for value in lineage}.items():
        org = base.partition("/")[0]
        if org in RESERVED_ORGS or base == repo.lower():
            missing.append(declared)
            continue
        folder = model_dir(root, base)
        if not path_within(folder / "armada.yaml", folder).is_file():
            missing.append(declared)
            continue
        canonical = read_yaml(folder / "huggingface.yaml", folder)["repo"]
        if not isinstance(canonical, str) or canonical.lower() != base:
            raise ValueError(f"{folder}: Hugging Face repo ID does not match its folder")
        existing.append(canonical)
    if len(existing) == 1 and not missing:
        return {"base_model": existing[0]}
    if lineage:
        return {"baseModelReview": {"candidates": existing, "missing": missing}}
    return {}


def new_entry(root, repo, filename):
    entry = model_dir(root, repo)
    if entry.exists() or entry.is_symlink():
        raise ValueError(f"{repo} already has a catalog entry")
    models = root / "models"
    generated = models / "v1" / filename
    path_within(generated, models)
    if generated.exists() or generated.is_symlink():
        raise ValueError(f"catalog filename {filename} already exists")
    for folder in iter_model_dirs(root):
        manifest = path_within(folder / "armada.yaml", folder)
        if manifest.is_file() and read_yaml(manifest, folder).get("catalog_filename", "").lower() == filename:
            raise ValueError(f"catalog filename {filename} is already assigned to {folder.relative_to(models)}")
    return entry


def write_entry(entry, hf, draft, recipe):
    rendered = {"huggingface.yaml": dump_yaml(hf).encode("utf-8")}
    if recipe:
        add_checkpoint_position(hf["content"], recipe["recommendations"], recipe["recommendation_sources"])
        draft["runtimes"] = {"vllm": {"active": recipe["snapshot_date"]}}
        rendered[f"vllm/{recipe['snapshot_date']}.yaml"] = dump_yaml(recipe).encode("utf-8")
    rendered["armada.yaml"] = dump_yaml(draft).encode("utf-8")
    # Reserve the new folder exclusively and write the build marker last.
    entry.parent.mkdir(exist_ok=True)
    entry.mkdir()
    try:
        for path, content in rendered.items():
            write_file(entry / path, content, entry)
    except BaseException:
        rmtree(entry)
        raise


def main(argv=None, root=ROOT):
    # The catalog root comes from this file's location, never from the command line.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", help="public Hugging Face org/model")
    parser.add_argument("--revision", help="full commit SHA (defaults to resolving main once)")
    parser.add_argument("--recipe-path", help="optional recipe path in the current vLLM main snapshot")
    parser.add_argument("--recipe-variant", help="upstream recipe variant, if applicable")
    options = parser.parse_args(argv)
    repo_match = HF_REPO.fullmatch(options.repo)
    if repo_match is None:
        parser.error("expected public Hugging Face org/model")
    org, model = repo_match["org"], repo_match["model"]
    repo = f"{org}/{model}"
    revision = None
    if options.revision is not None:
        sha_match = re.fullmatch(REVISION, options.revision)
        if sha_match is None:
            parser.error("expected a full lowercase commit SHA")
        revision = sha_match[0]
    if options.recipe_variant is not None and options.recipe_path is None:
        parser.error("--recipe-variant requires --recipe-path")

    try:
        root = Path(root).resolve(strict=True)
        filename = catalog_filename(f"{org.lower()}--{model.lower()}.yaml")
        new_entry(root, repo, filename)
        copied = datetime.now(timezone.utc).date().isoformat()
        recipe, load_format, tokenizer_mode, parsers = None, "auto", None, None
        if options.recipe_path:
            recipe, load_format, tokenizer_mode, parsers = recipe_pin(
                repo, options.recipe_path, options.recipe_variant,
            )
        hf, signature, providers, variant_label = fetch_checkpoint(
            repo, revision, load_format, tokenizer_mode, copied, read_organizations(root),
        )
        suggestions = model_suggestions(root / "models", hf, signature, parsers)
        base_review = base_model_review(root, hf["repo"], signature["baseModels"])
        identity = next(iter(providers.values())) if len(providers) == 1 else {}
        draft = draft_source(copied, filename, signature, suggestions, base_review, identity)
        entry = new_entry(root, repo, filename)
        write_entry(entry, hf, draft, recipe)
    except yaml.YAMLError:
        parser.error("invalid YAML in a recipe or catalog source")
    except (AttributeError, HTTPException, KeyError, OSError, TypeError, ValueError) as exc:
        parser.error(str(exc))

    print(f"Pinned {hf['repo']} to {hf['revision']}.")
    print(f"Wrote {2 + bool(recipe)} sources in {entry.relative_to(root)}.")
    for field, matches in suggestions["parserSuggestions"].items():
        for item in matches:
            print(f"{field}={item['value']} ({item['signal']}; {item['status']}).")
    for field in suggestions["parserConflicts"]:
        print(f"{field}: conflicting signals. Review research.parserConflicts.")
    if not identity:
        print("Base model organizations differ. Review catalog.modelProvider and catalog.logoUrl.")
    elif signature["baseModels"] and identity["modelProvider"] != hf["checkpointPublisher"]:
        base = base_review.get("base_model", ", ".join(signature["baseModels"]))
        print(f"{base} by {identity['company']}, {variant_label} by {hf['checkpointPublisher']}.")
    if "base_model" in base_review:
        print(f"Base model: {base_review['base_model']}.")
    if "baseModelReview" in base_review:
        for base in base_review["baseModelReview"]["missing"]:
            print(f"Base model {base} is absent from the catalog.")
        if base_review["baseModelReview"]["candidates"]:
            print("Review the model card's base model candidates in armada.yaml.")
    if draft.get("research_required"):
        unknown = ", ".join(suggestions["unknownArchitectures"]) or "no architecture declared"
        print(f"New architecture, needs research: {unknown}.")
    print(f"Review {(entry / 'armada.yaml').relative_to(root)}.")


if __name__ == "__main__":
    main()
