from datetime import datetime
from hashlib import sha256
import json
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request

import pytest
import yaml

import add_model


REPO = "TestOrg/Test-Model"
REVISION = "1" * 40
API = f"{add_model.HF}/api/models/{REPO}"
RAW = f"{add_model.HF}/{REPO}/raw/{REVISION}"
TREE = f"{API}/tree/{REVISION}"
RECIPE_PATH = "recipes/models/TestOrg/Test-Model.yaml"
RECIPE_COMMIT = "2" * 40
SNAPSHOT = {"sha": RECIPE_COMMIT, "commit": {"committer": {"date": "2026-12-08T14:30:00Z"}}}
ARCHITECTURE = "KnownForConditionalGeneration"
MODEL_PATH = "models/testorg/test-model"
BASE_LOGO = "https://example.com/base.png"
PUBLISHER_LOGO = "https://example.com/publisher.png"


@pytest.fixture
def root(tmp_path):
    catalog = tmp_path / "catalog"
    (catalog / "models").mkdir(parents=True)
    knowledge = catalog / "models/knowledge"
    knowledge.mkdir()
    (knowledge / "organizations.yaml").write_text(yaml.safe_dump({
        "Base-Org": {
            "modelProvider": "Base Maker", "logoUrl": BASE_LOGO,
            "company": "Base Company", "companySource": "https://example.com/base",
        },
        "TestOrg": {
            "modelProvider": "Checkpoint Maker", "logoUrl": PUBLISHER_LOGO,
            "company": "Checkpoint Company", "companySource": "https://example.com/checkpoint",
        },
    }), encoding="utf-8")
    for table, parser in (("tool-call-parsers", "known_tool"), ("reasoning-parsers", "known_reasoning")):
        (knowledge / f"{table}.yaml").write_text(yaml.safe_dump({
            "architectures": {ARCHITECTURE: {"parser": parser, "status": "Launch-verified"}},
        }), encoding="utf-8")
    return catalog


@pytest.fixture
def hf(monkeypatch):
    model = {"sha": REVISION, "id": REPO, "cardData": {"license": "apache-2.0"}, "gated": False, "private": False}
    data = {
        f"{API}/revision/main": (model, ""),
        f"{API}/revision/{REVISION}": (model, ""),
        f"{RAW}/config.json": ({"architectures": [ARCHITECTURE, "UnknownArchitecture"]}, ""),
        f"{TREE}?recursive=true": (
            [{"type": "file", "path": "model-00001.safetensors", "size": 50}],
            f'<{TREE}?cursor=next>; rel="next"',
        ),
        f"{TREE}?cursor=next": ([
            {"type": "file", "path": "model-00002.safetensors", "size": 25},
            {"type": "file", "path": "model.safetensors.index.json", "size": 3},
            {"type": "file", "path": "extras/unused.safetensors", "size": 75},
            {"type": "file", "path": "tokenizer_config.json", "size": 3},
        ], ""),
        f"{RAW}/tokenizer_config.json": ({"chat_template": "<think>"}, ""),
        f"{RAW}/model.safetensors.index.json": ({"weight_map": {
            "a": "model-00001.safetensors", "b": "model-00001.safetensors", "c": "model-00002.safetensors",
        }}, ""),
    }
    monkeypatch.setattr(add_model, "read_json", data.__getitem__)
    return data


def test_add_model_pins_facts_and_marks_parser_suggestions(root, hf, capsys):
    add_model.main([REPO], root=root)
    entry = root / MODEL_PATH
    assert sorted(path.name for path in entry.iterdir()) == ["armada.yaml", "huggingface.yaml"]
    checkpoint = yaml.safe_load((entry / "huggingface.yaml").read_text())
    assert list(checkpoint)[-1] == "content"
    assert checkpoint["repo"] == REPO
    assert checkpoint["revision"] == REVISION
    assert checkpoint["weightsBytes"] == 75
    assert checkpoint["safetensorsFiles"] == 2
    assert checkpoint["requiresAuth"] is False
    assert checkpoint["checkpointPublisher"] == "Checkpoint Maker"
    draft = yaml.safe_load((entry / "armada.yaml").read_text())
    assert draft["catalog_filename"] == "testorg--test-model.yaml"
    assert draft["status"] == "draft"
    assert draft["catalog"]["modelProvider"] == "Checkpoint Maker"
    assert draft["catalog"]["logoUrl"] == PUBLISHER_LOGO
    assert "targeted_releases" not in draft
    assert draft["research"]["parserOverrides"] == {}
    assert draft["research"]["checkpointSignature"]["templateMarkers"] == ["<think>"]
    assert draft["research"]["checkpointSignature"]["tokenizerFormat"] == "huggingface"
    assert draft["research_required"] is True
    assert draft["architectureReview"] == {
        "status": "new architecture, needs research", "unknown": ["UnknownArchitecture"],
    }
    for field, parser in (("toolCallParser", "known_tool"), ("reasoningParser", "known_reasoning")):
        item, = draft["parserSuggestions"][field]
        assert item["value"] == parser
        assert item["signal"] == "class only"
        assert item["status"] == f"inherited from {ARCHITECTURE}, not tested for this checkpoint"
    assert not (root / "models/v1").exists()
    assert "New architecture, needs research: UnknownArchitecture." in capsys.readouterr().out


def test_add_model_writes_optional_pinned_recipe(root, hf, monkeypatch):
    upstream = b"""model:
  model_id: TestOrg/Base
  min_vllm_version: "0.35.0"
  nightly_required: true
  base_args: [--load-format, mistral]
variants:
  quantized:
    model_id: TestOrg/Test-Model
    extra_args: [--load_format, safetensors]
"""

    class SnapshotClock(datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2026, 12, 10, tzinfo=tz)

    sources = {
        add_model.VLLM_MAIN: json.dumps(SNAPSHOT).encode(),
        f"https://raw.githubusercontent.com/{add_model.VLLM_REPO}/{RECIPE_COMMIT}/{RECIPE_PATH}": upstream,
    }
    monkeypatch.setattr(add_model, "datetime", SnapshotClock)
    monkeypatch.setattr(add_model, "fetch_recipe", sources.__getitem__)
    add_model.main([REPO, "--revision", REVISION,
                    "--recipe-path", RECIPE_PATH, "--recipe-variant", "quantized"], root=root)
    recipe = root / f"{MODEL_PATH}/vllm/2026-12-10.yaml"
    draft = yaml.safe_load((root / MODEL_PATH / "armada.yaml").read_text())
    assert draft["runtimes"] == {"vllm": {"active": "2026-12-10"}}
    assert yaml.safe_load(recipe.read_text()) == {
        "snapshot_date": "2026-12-10",
        "source": {
            "repo": add_model.VLLM_REPO,
            "commit": RECIPE_COMMIT,
            "upstream_commit_date": "2026-12-08",
            "retrieved": "2026-12-10",
        },
        "path": RECIPE_PATH,
        "sha256": sha256(upstream).hexdigest(),
        "upstream": {
            "model": {
                "min_vllm_version": "0.35.0", "nightly_required": True, "base_args": ["--load-format", "mistral"],
            },
            "variants": {"quantized": {"extra_args": ["--load_format", "safetensors"]}},
        },
        "launched_on": [],
        "recommendations": {"flags": ["--load-format", "mistral", "--load_format", "safetensors"]},
        "recommendation_sources": {"flags": f"{RECIPE_PATH}@{RECIPE_COMMIT}#model.base_args, variants.quantized.extra_args"},
        "serve": {"dType": ["auto"]},
        "variant": "quantized",
    }
    assert not (root / ".cache").exists()


def test_add_model_refuses_a_second_folder_for_same_repo(root, hf, capsys):
    add_model.main([REPO], root=root)
    with pytest.raises(SystemExit, match="2"):
        add_model.main([REPO.lower()], root=root)
    assert "already has a catalog entry" in capsys.readouterr().err
    assert list((root / "models/testorg").iterdir()) == [root / MODEL_PATH]


def test_add_model_rejects_repo_paths_that_could_escape(root):
    with pytest.raises(SystemExit, match="2"):
        add_model.main(["../sibling"], root=root)
    assert not (root / MODEL_PATH).exists()


def test_add_model_rejects_symlinked_org_directory(root, tmp_path, capsys):
    target = tmp_path / "outside"
    target.mkdir()
    org = root / "models/testorg"
    org.symlink_to(target, target_is_directory=True)
    with pytest.raises(SystemExit, match="2"):
        add_model.main([REPO], root=root)
    assert "path resolves outside" in capsys.readouterr().err
    assert not list(target.iterdir())


def test_add_model_rejects_symlink_at_new_entry(root, tmp_path, capsys):
    target = tmp_path / "outside"
    link = root / MODEL_PATH
    link.parent.mkdir()
    link.symlink_to(target, target_is_directory=True)
    with pytest.raises(SystemExit, match="2"):
        add_model.main([REPO], root=root)
    assert "path resolves outside" in capsys.readouterr().err
    assert link.is_symlink()
    assert not target.exists()


def test_add_model_refuses_cross_origin_checkpoint_pagination(root, hf, capsys):
    page = f"{TREE}?recursive=true"
    hf[page] = (hf[page][0], '<https://other.example/tree>; rel="next"')
    with pytest.raises(SystemExit, match="2"):
        add_model.main([REPO], root=root)
    assert "expected a Hugging Face HTTPS URL" in capsys.readouterr().err
    assert not (root / MODEL_PATH).exists()


def test_hf_redirects_are_disabled():
    original = Request(f"{RAW}/config.json")
    for url in (f"{add_model.HF}/other", "https://other.example/content"):
        assert add_model.NoRedirect().redirect_request(original, None, 307, "", {}, url) is None


def test_add_model_uses_hf_search_for_canonical_case(root, hf, monkeypatch):
    lowercase_url = f"{add_model.HF}/api/models/{REPO.lower()}/revision/main"
    query = urlencode({"search": REPO.lower(), "limit": 100})
    hf[f"{add_model.HF}/api/models?{query}"] = ([{"id": f"{REPO}-variant"}, {"id": REPO}], "")

    def read(url):
        if url == lowercase_url:
            raise HTTPError(url, 307, "redirect", {"Location": "https://other.example"}, None)
        return hf[url]

    monkeypatch.setattr(add_model, "read_json", read)
    add_model.main([REPO.lower()], root=root)
    checkpoint = yaml.safe_load((root / MODEL_PATH / "huggingface.yaml").read_text())
    assert checkpoint["repo"] == REPO


def test_add_model_links_only_cataloged_base(root, hf, capsys):
    base = root / "models/base-org/base-model"
    base.mkdir(parents=True)
    (base / "huggingface.yaml").write_text("repo: Base-Org/Base-Model\ncontent: {}\n")
    (base / "armada.yaml").write_text("catalog_filename: base.yaml\n")
    hf[f"{API}/revision/main"][0]["cardData"]["base_model"] = "base-org/base-model"
    hf[f"{API}/revision/main"][0]["tags"] = ["fp8"]
    add_model.main([REPO], root=root)
    draft = yaml.safe_load((root / MODEL_PATH / "armada.yaml").read_text())
    assert draft["base_model"] == "Base-Org/Base-Model"
    assert "baseModelReview" not in draft
    assert draft["catalog"]["modelProvider"] == "Base Maker"
    assert draft["catalog"]["logoUrl"] == BASE_LOGO
    checkpoint = yaml.safe_load((root / MODEL_PATH / "huggingface.yaml").read_text())
    assert checkpoint["checkpointPublisher"] == "Checkpoint Maker"
    assert "company" not in draft["catalog"]
    assert "companySource" not in draft["catalog"]
    assert "Base-Org/Base-Model by Base Company, FP8 by Checkpoint Maker." in capsys.readouterr().out


def test_add_model_records_absent_base(root, hf):
    hf[f"{API}/revision/main"][0]["cardData"]["base_model"] = "Base-Org/Base-Model"
    add_model.main([REPO], root=root)
    draft = yaml.safe_load((root / MODEL_PATH / "armada.yaml").read_text())
    assert "base_model" not in draft
    assert draft["baseModelReview"] == {"candidates": [], "missing": ["Base-Org/Base-Model"]}
    assert draft["catalog"]["modelProvider"] == "Base Maker"
    assert draft["catalog"]["logoUrl"] == BASE_LOGO


def test_add_model_flags_an_unmapped_base_organization(root, hf, capsys):
    hf[f"{API}/revision/main"][0]["cardData"]["base_model"] = "UnknownOrg/base-model"
    with pytest.raises(SystemExit, match="2"):
        add_model.main([REPO], root=root)
    assert "organization 'UnknownOrg' is missing. Add it to models/knowledge/organizations.yaml." in capsys.readouterr().err
    assert not (root / MODEL_PATH).exists()


def test_add_model_rejects_unsafe_recipe_yaml(root, monkeypatch, capsys):
    def fetch(url):
        if url == add_model.VLLM_MAIN:
            return json.dumps(SNAPSHOT).encode()
        return b"!!python/object:example.Unsafe {}"

    monkeypatch.setattr(add_model, "fetch_recipe", fetch)
    with pytest.raises(SystemExit, match="2"):
        add_model.main([REPO, "--recipe-path", RECIPE_PATH], root=root)
    assert "invalid YAML" in capsys.readouterr().err
    assert not (root / MODEL_PATH).exists()


def test_add_model_cleans_up_after_failed_write(root, hf, monkeypatch, capsys):
    write = add_model.write_file

    def partial_write(path, content, directory):
        if path.name == "armada.yaml":
            raise OSError("write failed")
        write(path, content, directory)

    monkeypatch.setattr(add_model, "write_file", partial_write)
    with pytest.raises(SystemExit, match="2"):
        add_model.main([REPO], root=root)
    assert "write failed" in capsys.readouterr().err
    assert not (root / MODEL_PATH).exists()
