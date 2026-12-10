"""Find catalog research relevant to a pinned model configuration."""

import re

from build_models import check_string_list, iter_model_dirs, path_within, read_yaml


PARSER_TABLES = {
    "toolCallParser": "tool-call-parsers.yaml",
    "reasoningParser": "reasoning-parsers.yaml",
}
SIGNALS = (
    "exact checkpoint launch test",
    "base_model launch test",
    "chat-template markers",
    "tokenizer format",
    "vLLM recipe",
    "class only",
)
TEMPLATE_COMMENT = re.compile(r"{#.*?#}", re.DOTALL)
MARKER = re.compile(
    r"</?\|?[A-Za-z][A-Za-z0-9_-]{0,47}\|?>"
    r"|<[A-Za-z][A-Za-z0-9_-]{0,47}="
    r"|\[/?[A-Z][A-Z_]{0,47}\]"
)


def checkpoint_signature(config, templates, tokenizer_format, base_models):
    architectures = config.get("architectures")
    if architectures is None:
        architectures = []
    check_string_list(architectures, "architectures")
    # Inspect literal delimiters. A repository's template is never evaluated.
    marker_sets = {
        tuple(sorted(set(MARKER.findall(TEMPLATE_COMMENT.sub("", template)))))
        for template in templates
    }
    signature = {
        "architectures": architectures,
        "modelType": config.get("model_type"),
        "tokenizerFormat": tokenizer_format,
        "templateMarkers": sorted({marker for markers in marker_sets for marker in markers}),
        "baseModels": list(base_models),
    }
    if len(marker_sets) > 1:
        signature["templateMarkerSets"] = [list(markers) for markers in sorted(marker_sets)]
    return signature


def matches_markers(rule, signature):
    for field in ("modelType", "tokenizerFormat"):
        if field in rule and rule[field] != signature[field]:
            return False
    markers = set(rule.get("templateMarkers", ()))
    observed = signature.get("templateMarkerSets", [signature["templateMarkers"]])
    return bool(markers) and any(markers.issubset(template) for template in observed)


def finding(architecture, value, signal, **evidence):
    status = f"inherited from {architecture}, not tested for this checkpoint"
    if signal == "exact checkpoint launch test":
        status = "launch-tested for this checkpoint revision"
    return {"value": value, "signal": signal, "status": status, "architecture": architecture, **evidence}


def launch_signal(checkpoint, revision, hf, signature):
    if not checkpoint or not revision:
        return None
    if checkpoint.lower() == hf["repo"].lower():
        return "exact checkpoint launch test" if revision == hf["revision"] else None
    if checkpoint.lower() in {repo.lower() for repo in signature["baseModels"]}:
        return "base_model launch test"
    return None


def row_findings(architecture, row, table, hf, signature):
    value = row["parser"]
    evidence = {"table": table}
    if row.get("evidence"):
        evidence["evidence"] = row["evidence"]
    if row.get("requiresChatTemplate"):
        evidence["requiresChatTemplate"] = row["requiresChatTemplate"]

    if value is not None:
        yield finding(architecture, value, "class only", **evidence)

    for rule in row.get("signatures", ()):
        if not matches_markers(rule, signature):
            continue
        rule_parser = rule.get("parser", value)
        matched = {**evidence, "markers": rule["templateMarkers"], "tokenizerFormat": signature["tokenizerFormat"]}
        lineage = {repo.lower() for repo in rule.get("baseModels", ())}
        bases = [repo for repo in signature["baseModels"] if repo.lower() in lineage]
        if bases:
            matched["matchingBaseModels"] = bases
        if rule.get("requiresChatTemplate"):
            matched["requiresChatTemplate"] = rule["requiresChatTemplate"]
        if rule.get("nativeTemplateLimitation"):
            matched["note"] = rule["nativeTemplateLimitation"]
            rule_parser = None
        yield finding(architecture, rule_parser, "chat-template markers", **matched)

    required_format = row.get("requiresTokenizerFormat")
    if required_format and signature["tokenizerFormat"] not in (None, required_format):
        note = f"documented setup uses {required_format} tokenization, observed {signature['tokenizerFormat']}"
        yield finding(architecture, None, "tokenizer format", note=note, **evidence)

    if row.get("recipeEvidence") and value is not None:
        yield finding(architecture, value, "vLLM recipe", source=row["recipeEvidence"], **evidence)

    if row.get("status") == "Launch-verified" and value is not None:
        checkpoint, revision = row.get("exampleCheckpoint"), row.get("revision")
        signal = launch_signal(checkpoint, revision, hf, signature)
        if signal:
            yield finding(architecture, value, signal, checkpoint=checkpoint, revision=revision, **evidence)


def catalog_launches(models):
    for entry in iter_model_dirs(models.parent):
        source = path_within(entry / "armada.yaml", entry)
        if not source.is_file():
            continue
        launch = read_yaml(source, entry).get("research", {}).get("launchEvidence", {})
        if not launch.get("date"):
            continue
        hf = read_yaml(entry / "huggingface.yaml", entry)
        # A dated launch can be relevant without tying a parser result to this pin.
        revision = hf["revision"]
        prefix = launch.get("checkpointRevisionPrefix")
        pinned = isinstance(prefix, str) and bool(prefix) and revision.startswith(prefix)
        parsers = launch.get("parsers", {}) if pinned else {}
        yield hf["content"], {
            "checkpoint": hf["repo"],
            "date": launch["date"],
            "revision": revision if pinned else None,
            "source": str(source.relative_to(models.parent)),
            "architectures": hf["content"].get("architectures") or [],
        }, parsers


def matching_template_families(tables, signature):
    return {
        rule["templateFamily"]
        for rows in tables.values()
        for architecture in signature["architectures"]
        for rule in rows.get(architecture, {}).get("signatures", ())
        if rule.get("templateFamily") and matches_markers(rule, signature)
    }


def sibling_relationship(tables, target, candidate, families):
    candidate_architectures = candidate.get("architectures") or []
    if set(target["architectures"]).intersection(candidate_architectures):
        return "same architecture"
    if any(
        rule.get("templateFamily") in families and rule.get("modelType") == candidate.get("model_type")
        for rows in tables.values()
        for architecture in candidate_architectures
        for rule in rows.get(architecture, {}).get("signatures", ())
    ):
        return "same documented template family"
    return None


def layer_findings(models, hf, signature):
    config = hf["content"].get("text_config") or hf["content"]
    layer_types = config.get("layer_types")
    if not layer_types:
        return {}
    config_source = "pinned Hugging Face config.json"
    result = {"layerTypes": {"value": layer_types, "source": config_source}}
    path = "models/knowledge/attention.yaml"
    source = path_within(models.parent / path, models)
    profiles = read_yaml(source, models)["architectures"] if source.is_file() else {}
    for architecture in signature["architectures"]:
        profile = profiles.get(architecture, {})
        applicable = {kind: rule for kind, rule in profile.get("byLayerType", {}).items() if kind in layer_types}
        if applicable:
            rules = {"byLayerType": applicable, "sharedLayers": profile["sharedLayers"]}
            result["kvRules"] = finding(architecture, rules, "architecture and configured layer types", source=path)
            parameters = {key: config[key] for key in ("sliding_window", "num_kv_shared_layers") if key in config}
            if parameters:
                result["kvParameters"] = {"value": parameters, "source": config_source}
            break
    return result


def ranked_findings(candidates):
    # The best-supported source for each distinct answer remains visible in a conflict.
    by_value = {}
    for candidate in sorted(candidates, key=lambda result: SIGNALS.index(result["signal"])):
        by_value.setdefault(candidate["value"], candidate)
    return list(by_value.values())


def model_suggestions(models, hf, signature, recipe_parsers=None):
    knowledge = path_within(models / "knowledge", models)
    tables = {
        field: read_yaml(knowledge / name, knowledge)["architectures"]
        for field, name in PARSER_TABLES.items()
    }
    architectures = signature["architectures"]
    known = set().union(*tables.values())
    findings = {field: [] for field in PARSER_TABLES}
    suggested, conflicts, siblings = {}, {}, []
    families = matching_template_families(tables, signature)

    for config, launch, parsers in catalog_launches(models):
        signal = launch_signal(launch["checkpoint"], launch["revision"], hf, signature)
        if signal:
            architecture = next(iter(config.get("architectures") or architectures), None)
            for field, value in parsers.items():
                findings[field].append(finding(architecture, value, signal, **launch))
        if launch["checkpoint"].lower() != hf["repo"].lower():
            relationship = sibling_relationship(tables, signature, config, families)
            if relationship:
                siblings.append({**launch, "relationship": relationship})

    for field, rows in tables.items():
        candidates = findings[field]
        if recipe_parsers and field in recipe_parsers:
            architecture = next(iter(architectures), None)
            candidates.append(finding(architecture, recipe_parsers[field], "vLLM recipe", source="pinned checkpoint recipe"))
        for architecture in architectures:
            if architecture in rows:
                table = f"models/knowledge/{PARSER_TABLES[field]}"
                candidates.extend(row_findings(architecture, rows[architecture], table, hf, signature))
        ranked = ranked_findings(candidates)
        if len(ranked) > 1 or (ranked and ranked[0]["value"] is None):
            conflicts[field] = ranked
        elif ranked:
            suggested[field] = ranked

    return {
        "parserSuggestions": suggested,
        "parserConflicts": conflicts,
        "architectureSuggestions": layer_findings(models, hf, signature),
        "siblingLaunches": siblings,
        "unknownArchitectures": [architecture for architecture in architectures if architecture not in known],
    }
