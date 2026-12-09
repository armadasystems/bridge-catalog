from contextlib import redirect_stderr, redirect_stdout
from hashlib import sha256
from io import StringIO
from pathlib import Path
import shutil
from subprocess import CompletedProcess
from urllib.error import URLError

import pytest
import yaml

from build_models import RECIPE_CACHE, ROOT, main


@pytest.fixture
def catalog(tmp_path, monkeypatch):
    def offline(*args, **kwargs):
        raise URLError("network unavailable in tests")

    monkeypatch.setattr("build_models.fetch_recipe", offline)
    shutil.copytree(ROOT / "models/sources", tmp_path / "models/sources")
    cache = tmp_path / RECIPE_CACHE
    cache.mkdir(parents=True)
    for manifest in sorted((tmp_path / "models/sources/vllm/v0.34.0").glob("*.yaml")):
        pin = yaml.safe_load(manifest.read_text())
        # The checked-in v1 recipe block embeds the original bytes with six spaces of indentation.
        output = (ROOT / "models/v1" / manifest.name).read_bytes()
        metadata = output.split(b"\n  vllmRecipe:\n", 1)[1]
        block = metadata.split(b"\n    recipe:\n", 1)[1].rsplit(b"\ntracking:", 1)[0]
        raw = b"".join(line.removeprefix(b"      ") for line in block.splitlines(keepends=True))
        digest = sha256(raw).hexdigest()
        assert digest == pin["sha256"], manifest.name
        (cache / f"{digest}.yaml").write_bytes(raw)
    return tmp_path


def run_build(root, *args, check=True):
    argv = [*args]
    stdout = StringIO()
    stderr = StringIO()
    with redirect_stdout(stdout), redirect_stderr(stderr):
        try:
            returncode = main(argv, root=root)
        except SystemExit as exc:
            returncode = exc.code
    result = CompletedProcess(argv, returncode, stdout.getvalue(), stderr.getvalue())
    if check:
        assert result.returncode == 0, result.stdout + result.stderr
    return result


def test_build_catalog_from_sources(catalog):
    run_build(catalog)
    expected = {path.name: path.read_bytes() for path in (ROOT / "models/v1").glob("*.yaml")}
    actual = {path.name: path.read_bytes() for path in (catalog / "models/v1").glob("*.yaml")}
    assert actual == expected
    assert run_build(catalog, "--check").returncode == 0


def test_projection_keeps_context_caps_and_parser_overrides(catalog):
    run_build(catalog)
    output = catalog / "models/v1"

    gemma = yaml.safe_load((output / "gemma-4-12b-it.yaml").read_text())
    assert gemma["metadata"]["hfConfig"]["content"]["text_config"]["max_position_embeddings"] == 262144
    assert gemma["config"]["maxPositionEmbeddings"] == 131072
    assert gemma["config"]["toolCallParser"] == "gemma4"

    mistral = yaml.safe_load((output / "mistral-large-4-1t-a52b.yaml").read_text())
    assert mistral["metadata"]["vllmRecipe"]["recipe"]["model"]["context_length"] == 1048576
    assert mistral["config"]["maxPositionEmbeddings"] == 262144

    phi = yaml.safe_load((output / "phi-4-mini-instruct.yaml").read_text())
    assert phi["source"]["revision"] == phi["metadata"]["hfConfig"]["revision"]
    assert phi["config"] == {"maxPositionEmbeddings": 131072}

    gpt_oss = yaml.safe_load((output / "openai-gpt-oss-120B.yaml").read_text())
    assert gpt_oss["source"]["license"] == "apache-2.0"
    assert gpt_oss["resourceRequirements"]["requiredDiscSizeInGb"] == 67
    assert gpt_oss["config"]["reasoningParser"] == "openai_gptoss"

    nano = yaml.safe_load((output / "nvidia-nemotron-3-nano-4b-bf16.yaml").read_text())
    assert nano["config"]["reasoningParser"] == "nemotron_v3"


def test_build_copies_owned_metadata_and_derives_checkpoint_fields(catalog):
    sources = catalog / "models/sources"
    filename = "phi-4-mini-instruct.yaml"
    hf = sources / "huggingface" / filename
    hf.write_text(hf.read_text().replace("max_position_embeddings: 131072", "max_position_embeddings: 65536"))
    upstream = sources / "vllm/v0.34.0" / filename
    pin = yaml.safe_load(upstream.read_text())
    cache = catalog / RECIPE_CACHE
    raw = (cache / f"{pin['sha256']}.yaml").read_bytes().replace(b'title: "Phi-4"', b'title: "Phi-4 test"')
    pin["sha256"] = sha256(raw).hexdigest()
    (cache / f"{pin['sha256']}.yaml").write_bytes(raw)
    upstream.write_text(yaml.safe_dump(pin, sort_keys=False))
    armada = sources / "armada" / filename
    armada.write_text(armada.read_text().replace("sovereignAligned: true", "sovereignAligned: false"))

    run_build(catalog)
    model = yaml.safe_load((catalog / "models/v1" / filename).read_text())
    assert model["config"]["maxPositionEmbeddings"] == 65536
    assert model["metadata"]["hfConfig"]["content"]["max_position_embeddings"] == 65536
    assert model["metadata"]["vllmRecipe"]["recipe"]["meta"]["title"] == "Phi-4 test"
    assert model["metadata"]["sovereignAligned"] is False


@pytest.mark.parametrize(
    ("change", "message"),
    [("content", "changed output"), ("missing", "missing output"), ("extra", "stale output")],
)
def test_check_reports_drift_without_writing(catalog, change, message):
    run_build(catalog)
    output = catalog / "models/v1"
    path = output / "gemma-4-26b-a4b-it.yaml"
    if change == "content":
        path.write_bytes(b"# hand edit\n" + path.read_bytes())
    elif change == "missing":
        path.unlink()
    else:
        path = output / "old/stale.yml"
        path.parent.mkdir()
        path.write_text("id: stale\n")

    before = path.read_bytes() if path.exists() else None
    result = run_build(catalog, "--check", check=False)
    assert result.returncode == 1
    assert f"{message}: {path.relative_to(catalog)}" in result.stdout
    assert (path.read_bytes() if path.exists() else None) == before

    if change == "extra":
        path.unlink()
    run_build(catalog)
    assert run_build(catalog, "--check").returncode == 0


def test_build_requires_all_three_inputs_before_writing(catalog):
    missing = Path("models/sources/vllm/v0.34.0/qwen3-8-27b.yaml")
    (catalog / missing).unlink()
    result = run_build(catalog, check=False)
    assert result.returncode == 1
    assert str(missing) in result.stderr
    assert not (catalog / "models/v1").exists()


@pytest.mark.parametrize("corrupt", [False, True])
def test_build_reports_missing_or_corrupt_recipe_cache(catalog, corrupt):
    pin = yaml.safe_load((catalog / "models/sources/vllm/v0.34.0/gemma-4-26b-a4b-it.yaml").read_text())
    cached = catalog / RECIPE_CACHE / f"{pin['sha256']}.yaml"
    if corrupt:
        cached.write_bytes(b"wrong recipe")
    else:
        cached.unlink()

    result = run_build(catalog, check=False)
    assert result.returncode == 1
    message = "vLLM recipe SHA-256 mismatch" if corrupt else "No cached recipe"
    assert message in result.stderr
    assert not (catalog / "models/v1").exists()


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("repo", "https://example.invalid/vllm-project/vllm", "expected recipe repository"),
        ("repo", "another-owner/vllm", "expected recipe repository"),
        ("commit", "a" * 39, "40 lowercase hex characters"),
        ("commit", "g" * 40, "40 lowercase hex characters"),
        ("commit", "A" * 40, "40 lowercase hex characters"),
        ("path", "recipes/models/../example.yaml", "expected a relative recipe YAML path"),
        ("path", "recipes/models/example..yaml", "expected a relative recipe YAML path"),
        ("path", "/recipes/models/example.yaml", "expected a relative recipe YAML path"),
        ("path", "https://example.invalid/recipes/models/example.yaml", "expected a relative recipe YAML path"),
        ("path", "docs/example.yaml", "expected a relative recipe YAML path"),
        ("path", "recipes/models/example.json", "expected a relative recipe YAML path"),
    ],
)
def test_build_rejects_invalid_recipe_pins(catalog, field, value, message):
    manifest = catalog / "models/sources/vllm/v0.34.0/gemma-4-26b-a4b-it.yaml"
    pin = yaml.safe_load(manifest.read_text())
    (catalog / RECIPE_CACHE / f"{pin['sha256']}.yaml").unlink()
    pin[field] = value
    manifest.write_text(yaml.safe_dump(pin, sort_keys=False))

    result = run_build(catalog, check=False)

    assert result.returncode == 1
    assert message in result.stderr


def test_build_fetches_and_caches_a_valid_pinned_recipe(catalog, monkeypatch):
    manifest = catalog / "models/sources/vllm/v0.34.0/gemma-4-26b-a4b-it.yaml"
    pin = yaml.safe_load(manifest.read_text())
    cached = catalog / RECIPE_CACHE / f"{pin['sha256']}.yaml"
    raw = cached.read_bytes()
    cached.unlink()

    def fetch(url):
        assert url == f"https://raw.githubusercontent.com/vllm-project/vllm/{pin['commit']}/{pin['path']}"
        return raw

    monkeypatch.setattr("build_models.fetch_recipe", fetch)
    run_build(catalog)

    assert cached.read_bytes() == raw


@pytest.mark.parametrize(
    "relative",
    [
        Path("models"),
        Path("models/sources/armada"),
        Path("models/sources/armada/gemma-4-26b-a4b-it.yaml"),
        Path("models/sources/huggingface/gemma-4-26b-a4b-it.yaml"),
        Path("models/sources/vllm/v0.34.0/gemma-4-26b-a4b-it.yaml"),
        RECIPE_CACHE,
    ],
)
def test_build_rejects_source_and_cache_symlinks_outside_allowed_trees(catalog, relative):
    path = catalog / relative
    outside = catalog / "outside"
    is_directory = path.is_dir()
    path.rename(outside)
    path.symlink_to(outside, target_is_directory=is_directory)

    result = run_build(catalog, check=False)

    assert result.returncode == 1
    assert str(path) in result.stderr
    assert "path resolves outside" in result.stderr


@pytest.mark.parametrize("has_target", [True, False])
def test_build_rejects_cache_file_symlink_outside_cache(catalog, has_target):
    manifest = catalog / "models/sources/vllm/v0.34.0/gemma-4-26b-a4b-it.yaml"
    pin = yaml.safe_load(manifest.read_text())
    cached = catalog / RECIPE_CACHE / f"{pin['sha256']}.yaml"
    outside = catalog / "outside.yaml"
    if has_target:
        cached.rename(outside)
    else:
        cached.unlink()
    cached.symlink_to(outside)

    result = run_build(catalog, check=False)

    assert result.returncode == 1
    assert f"{cached}: path resolves outside" in result.stderr
    assert outside.exists() == has_target


@pytest.mark.parametrize("args", [(), ("--check",)])
@pytest.mark.parametrize("relative", ["models/v1", "models/v1/gemma-4-26b-a4b-it.yaml"])
def test_build_rejects_output_symlink_outside_models(catalog, args, relative):
    path = catalog / relative
    outside = catalog / "outside"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.symlink_to(outside, target_is_directory=path.name == "v1")

    result = run_build(catalog, *args, check=False)

    assert result.returncode == 1
    assert f"{path}: path resolves outside" in result.stderr
    assert not outside.exists()


def test_build_rejects_python_object_yaml_tag(catalog):
    source = catalog / "models/sources/armada/gemma-4-26b-a4b-it.yaml"
    with source.open("a", encoding="utf-8") as stream:
        stream.write("\nunexpected: !!python/object:builtins.object {}\n")

    result = run_build(catalog, check=False)

    assert result.returncode == 1
    assert "could not determine a constructor" in result.stderr
    assert not (catalog / "models/v1").exists()


@pytest.mark.parametrize(
    ("source", "section", "field", "scalar"),
    [
        ("armada", "catalog", "tags", "chat"),
        ("vllm/v0.34.0", "serve", "dType", "auto"),
    ],
)
def test_build_rejects_scalar_where_list_is_required(catalog, source, section, field, scalar):
    path = catalog / f"models/sources/{source}/gemma-4-26b-a4b-it.yaml"
    data = yaml.safe_load(path.read_text())
    data[section][field] = scalar
    path.write_text(yaml.safe_dump(data, sort_keys=False))

    result = run_build(catalog, check=False)
    assert result.returncode == 1
    assert f"{field} must be a list" in result.stderr
    assert not (catalog / "models/v1").exists()


def test_root_is_not_a_command_line_option(tmp_path):
    result = run_build(tmp_path, "--root", str(tmp_path), check=False)
    assert result.returncode == 2
    assert "unrecognized arguments: --root" in result.stderr
