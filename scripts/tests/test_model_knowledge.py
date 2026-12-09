from pathlib import Path
from shutil import copytree

import pytest
import yaml

from model_knowledge import checkpoint_signature, model_suggestions


ROOT = Path(__file__).resolve().parents[2]
GEMMA = "Gemma4ForConditionalGeneration"
GEMMA_UNIFIED = "Gemma4UnifiedForConditionalGeneration"
TEMPLATE = "<|tool_call>call:test{}<tool_call|> <|think|> <|channel>thought<channel|>"


def write_yaml(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(data), encoding="utf-8")


@pytest.fixture
def models(tmp_path):
    models = tmp_path / "models"
    copytree(ROOT / "models/knowledge", models / "knowledge")
    hf = {
        "repo": "google/gemma-4-26B-A4B-it",
        "revision": "c" * 40,
        "content": {"architectures": [GEMMA], "model_type": "gemma4"},
    }
    model = models / hf["repo"].lower()
    write_yaml(model / "huggingface.yaml", hf)
    write_yaml(model / "armada.yaml", {"research": {"launchEvidence": {
        "date": "2026-12-06",
        "checkpointRevisionPrefix": "c" * 8,
        "parsers": {"toolCallParser": "gemma4"},
    }}})
    return models


def test_gemma_12b_markers_choose_parsers_and_show_related_launch(models):
    hf = {"repo": "google/gemma-4-12B-it", "revision": "d" * 40, "content": {
        "architectures": [GEMMA_UNIFIED],
        "model_type": "gemma4_unified",
        "text_config": {"layer_types": ["sliding_attention", "full_attention"], "sliding_window": 1024},
    }}
    signature = checkpoint_signature(hf["content"], [TEMPLATE], "huggingface", ["google/gemma-4-12B"])
    expected = {"toolCallParser": "gemma4", "reasoningParser": "gemma4"}
    result = model_suggestions(models, hf, signature, expected)
    assert set(result["parserSuggestions"]) == set(expected)
    for field, value in expected.items():
        suggestion, = result["parserSuggestions"][field]
        assert suggestion["value"] == value
        assert suggestion["signal"] == "chat-template markers"
        assert suggestion["status"] == f"inherited from {GEMMA_UNIFIED}, not tested for this checkpoint"
    sibling, = result["siblingLaunches"]
    assert sibling["relationship"] == "same documented template family"
    assert sibling["architectures"] == [GEMMA]
    assert sibling["date"] == "2026-12-06"
    assert result["architectureSuggestions"]["layerTypes"]["value"] == ["sliding_attention", "full_attention"]
    assert result["architectureSuggestions"]["kvRules"]["status"].startswith(f"inherited from {GEMMA_UNIFIED}")
    assert result["architectureSuggestions"]["kvParameters"]["value"] == {"sliding_window": 1024}


@pytest.mark.parametrize(("repo", "revision", "bases", "signal"), [
    ("google/gemma-4-26B-A4B-it", "c" * 40, [], "exact checkpoint launch test"),
    ("google/gemma-4-26B-A4B-it", "e" * 40, [], "chat-template markers"),
    ("someone/gemma-4-26b-fp8", "f" * 40, ["google/gemma-4-26B-A4B-it"], "base_model launch test"),
])
def test_pinned_launch_outranks_template_only_for_tested_field(models, repo, revision, bases, signal):
    config = {"architectures": [GEMMA], "model_type": "gemma4"}
    signature = checkpoint_signature(config, [TEMPLATE], "huggingface", bases)
    result = model_suggestions(models, {"repo": repo, "revision": revision, "content": config}, signature)
    assert result["parserSuggestions"]["toolCallParser"][0]["signal"] == signal
    assert result["parserSuggestions"]["reasoningParser"][0]["signal"] == "chat-template markers"


def test_conflicting_recipe_leaves_parser_for_review(models):
    config = {"architectures": [GEMMA], "model_type": "gemma4"}
    signature = checkpoint_signature(config, [TEMPLATE], "huggingface", [])
    hf = {"repo": "alt/gemma", "revision": "b" * 40, "content": config}
    result = model_suggestions(models, hf, signature, {"toolCallParser": "hermes"})
    assert "toolCallParser" not in result["parserSuggestions"]
    conflict = result["parserConflicts"]["toolCallParser"]
    assert [(item["value"], item["signal"]) for item in conflict] == [
        ("gemma4", "chat-template markers"), ("hermes", "vLLM recipe"),
    ]


def test_phi_native_template_requires_explicit_review(models):
    config = {"architectures": ["Phi3ForCausalLM"], "model_type": "phi3"}
    signature = checkpoint_signature(config, ["<|tool|>"], "huggingface", [])
    hf = {"repo": "microsoft/Phi-4-mini-instruct", "revision": "b" * 40, "content": config}
    result = model_suggestions(models, hf, signature)
    assert "toolCallParser" not in result["parserSuggestions"]
    unsupported, replacement = result["parserConflicts"]["toolCallParser"]
    assert unsupported["value"] is None
    assert "0 of 3" in unsupported["note"]
    assert replacement["value"] == "phi4_mini_json"
    assert replacement["requiresChatTemplate"] == "examples/tool_chat_template_phi4_mini.jinja"


@pytest.mark.parametrize(("templates", "format", "expected"), [
    (["<tool_call> </tool_call>"], "huggingface", "hermes"),
    (["[TOOL_CALLS]"], "mistral", "mistral"),
    (["<tool_call>", "</tool_call>"], "huggingface", None),
    (["{# <tool_call> </tool_call> #}"], "huggingface", None),
    (["[TOOL_CALLS]"], "huggingface", None),
])
def test_one_class_can_match_distinct_template_signatures(models, templates, format, expected):
    config = {"architectures": ["SharedForCausalLM"], "model_type": "shared"}
    hf = {"repo": "alt/shared", "revision": "b" * 40, "content": config}
    write_yaml(models / "knowledge/tool-call-parsers.yaml", {"architectures": {"SharedForCausalLM": {
        "parser": None,
        "signatures": [
            {"modelType": "shared", "tokenizerFormat": "huggingface", "parser": "hermes",
             "templateMarkers": ["<tool_call>", "</tool_call>"]},
            {"modelType": "shared", "tokenizerFormat": "mistral", "parser": "mistral",
             "templateMarkers": ["[TOOL_CALLS]"]},
        ],
    }}})
    signature = checkpoint_signature(config, templates, format, [])
    result = model_suggestions(models, hf, signature)
    suggestions = result["parserSuggestions"].get("toolCallParser", [])
    assert [item["value"] for item in suggestions] == ([expected] if expected else [])
