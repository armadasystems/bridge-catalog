from contextlib import redirect_stderr, redirect_stdout
from hashlib import sha256
from io import StringIO
from pathlib import Path
import shutil
from subprocess import CompletedProcess
from urllib.error import URLError

import pytest
import yaml

from build_models import (
    NIM_CACHE, ORGANIZATIONS, RECIPE_CACHE, RESERVED_ORGS, ROOT, SGLANG_CACHE, main, recipe_recommendations,
)

MODELS = Path("models")
GEMMA = MODELS / "google/gemma-4-26b-a4b-it"
PHI = MODELS / "microsoft/phi-4-mini-instruct"
QWEN = MODELS / "qwen/qwen3.8-27b"
ACTIVE_SNAPSHOT = "2026-12-07"
SNAPSHOT_PIN = Path("vllm") / f"{ACTIVE_SNAPSHOT}.yaml"
NEWER_PIN = Path("vllm/2026-12-10.yaml")

SGLANG_PIN = Path("sglang/2026-12-09.yaml")
NIM_PIN = Path("nim/2.1.7.yaml")


def seed_runtime_fixture(source, raw, cache, extension=""):
    # Only the temporary manifest uses the fixture digest. The checked-in pin keeps the upstream SHA-256.
    digest = sha256(raw).hexdigest()
    source["sha256"] = digest
    cache.mkdir(parents=True, exist_ok=True)
    (cache / f"{digest}{extension}").write_bytes(raw)


@pytest.fixture
def catalog(tmp_path, monkeypatch):
    def offline(*args, **kwargs):
        raise URLError("network unavailable in tests")

    monkeypatch.setattr("build_models.fetch_recipe", offline)
    shutil.copytree(ROOT / MODELS, tmp_path / MODELS, ignore=shutil.ignore_patterns(*RESERVED_ORGS, "provenance"))
    (tmp_path / ORGANIZATIONS).parent.mkdir(exist_ok=True)
    shutil.copyfile(ROOT / ORGANIZATIONS, tmp_path / ORGANIZATIONS)
    fixtures = ROOT / "scripts/tests/fixtures/nim-metadata"
    for manifest in (tmp_path / MODELS).glob("*/*/sglang/*.yaml"):
        pin = yaml.safe_load(manifest.read_text())
        for source in (pin, pin["sources"]["command"]):
            raw = f"Synthetic SGLang source for {source['path']}\n".encode()
            seed_runtime_fixture(source, raw, tmp_path / SGLANG_CACHE)
        manifest.write_text(yaml.safe_dump(pin))
    for manifest in (tmp_path / MODELS).glob("*/*/nim/*.yaml"):
        pin = yaml.safe_load(manifest.read_text())
        model = manifest.parent.parent.name
        raw = (fixtures / f"synthetic-{model}-{manifest.stem}.json").read_bytes()
        seed_runtime_fixture(pin, raw, tmp_path / NIM_CACHE, ".json")
        manifest.write_text(yaml.safe_dump(pin))
    cache = tmp_path / RECIPE_CACHE
    cache.mkdir(parents=True)
    for manifest in sorted((tmp_path / MODELS).glob(f"*/*/{SNAPSHOT_PIN}")):
        pin = yaml.safe_load(manifest.read_text())
        if pin.get("unsupported"):
            continue
        # The checked-in v1 recipe block embeds the original bytes with six spaces of indentation.
        armada = yaml.safe_load(manifest.parent.parent.joinpath("armada.yaml").read_text())
        output = (ROOT / "models/v1" / armada["catalog_filename"]).read_bytes()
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


def test_build_catalog_from_entry_folders(catalog):
    run_build(catalog)
    expected = {path.name: path.read_bytes() for path in (ROOT / "models/v1").glob("*.yaml")}
    actual = {path.name: path.read_bytes() for path in (catalog / "models/v1").glob("*.yaml")}
    assert actual == expected
    assert run_build(catalog, "--check").returncode == 0


def test_build_and_checks_read_only_the_active_pin(catalog):
    (catalog / GEMMA / NEWER_PIN).write_text("[invalid offline snapshot\n")

    run_build(catalog)
    run_build(catalog, "--check", "--provenance")

    output = MODELS / "v1" / f"{GEMMA.name}.yaml"
    assert (catalog / output).read_bytes() == (ROOT / output).read_bytes()


def test_coverage_explains_changes_in_newer_inactive_pins(catalog):
    shutil.rmtree(catalog / RECIPE_CACHE)
    file = catalog / GEMMA / NEWER_PIN
    pin = yaml.safe_load(file.read_text())
    pin["upstream"]["model"].update(min_vllm_version="0.35.0", nightly_required=True, docker_image="example:nightly")
    pin["upstream"]["meta"]["hardware"]["h100"] = "unsupported"
    file.write_text(yaml.safe_dump(pin))

    coverage = run_build(catalog, "--coverage").stdout

    assert f"{GEMMA.parent.name}/{GEMMA.name}: active {ACTIVE_SNAPSHOT}; inactive {NEWER_PIN.stem}" in coverage
    assert "model.min_vllm_version: '0.25.0' -> '0.35.0'" in coverage
    assert "model.nightly_required: None -> True" in coverage
    assert "model.docker_image: None -> 'example:nightly'" in coverage
    assert "meta.hardware.h100: 'verified' -> 'unsupported'" in coverage
    assert "hardware_overrides.xpu.extra_args: -'--enforce-eager'" in coverage
    assert not (catalog / RECIPE_CACHE).exists()


@pytest.mark.parametrize("args", [(), ("--check",), ("--coverage",)])
def test_missing_active_pin_does_not_fall_back_to_newer_snapshot(catalog, args):
    (catalog / GEMMA / SNAPSHOT_PIN).unlink()
    assert (catalog / GEMMA / NEWER_PIN).is_file()

    result = run_build(catalog, *args, check=False)

    assert result.returncode == 1
    assert f"{GEMMA / SNAPSHOT_PIN}: missing active vllm file" in result.stderr


def test_provider_and_logo_follow_map_with_independent_overrides(catalog):
    mapping = catalog / ORGANIZATIONS
    organizations = yaml.safe_load(mapping.read_text())
    organizations["google"] = {
        "modelProvider": "Gemma Maker",
        "logoUrl": "https://example.com/gemma.png",
        "company": "Google",
        "companySource": "https://example.com/gemma",
    }
    mapping.write_text(yaml.safe_dump(organizations))
    manifest = catalog / GEMMA / "armada.yaml"
    source = yaml.safe_load(manifest.read_text())
    output = catalog / MODELS / "v1" / source["catalog_filename"]

    run_build(catalog)
    entry = yaml.safe_load(output.read_text())
    assert entry["modelProvider"] == "Gemma Maker"
    assert entry["logoUrl"] == "https://example.com/gemma.png"
    assert "company" not in entry
    assert "companySource" not in entry

    source["catalog"]["modelProvider"] = "Custom Name"
    manifest.write_text(yaml.safe_dump(source))
    run_build(catalog)
    entry = yaml.safe_load(output.read_text())
    assert entry["modelProvider"] == "Custom Name"
    assert entry["logoUrl"] == "https://example.com/gemma.png"

    del source["catalog"]["modelProvider"]
    source["catalog"]["logoUrl"] = ""
    manifest.write_text(yaml.safe_dump(source))
    run_build(catalog)
    entry = yaml.safe_load(output.read_text())
    assert entry["modelProvider"] == "Gemma Maker"
    assert entry["logoUrl"] == ""


def test_build_flags_an_unmapped_checkpoint_organization(catalog):
    mapping = catalog / ORGANIZATIONS
    organizations = yaml.safe_load(mapping.read_text())
    del organizations["Qwen"]
    mapping.write_text(yaml.safe_dump(organizations))
    result = run_build(catalog, check=False)
    assert result.returncode != 0
    assert "organization 'Qwen' is missing. Add it to models/knowledge/organizations.yaml." in result.stderr


@pytest.mark.parametrize(
    ("runtime", "cache", "extension"),
    [(SGLANG_PIN, SGLANG_CACHE, ""), (NIM_PIN, NIM_CACHE, ".json")],
)
def test_runtime_build_verifies_cached_source(catalog, runtime, cache, extension):
    manifest = catalog / GEMMA / runtime
    pin = yaml.safe_load(manifest.read_text())
    digest = pin["sources"]["command"]["sha256"] if runtime == SGLANG_PIN else pin["sha256"]
    (catalog / cache / f"{digest}{extension}").write_bytes(b"wrong upstream content")

    result = run_build(catalog, check=False)
    assert result.returncode == 1
    assert str(runtime) in result.stderr
    assert digest in result.stderr
    assert "SHA-256 mismatch" in result.stderr
    assert not (catalog / MODELS / "v1").exists()


@pytest.mark.parametrize(
    ("runtime", "change", "message"),
    [
        (SGLANG_PIN, {"source": {"repo": "another-owner/sglang"}}, "expected SGLang repository"),
        (SGLANG_PIN, {"source": {"retrieved": "2026-12-08"}}, "SGLang filename must match source.retrieved"),
        (SGLANG_PIN, {"path": "docs/cookbook/../example.mdx"}, "invalid SGLang cookbook or command source path"),
        (NIM_PIN, {"sourceUrl": "https://example.invalid/metadata"}, "expected the allowlisted NGC metadata URL"),
    ],
)
def test_runtime_build_rejects_invalid_source_locations(catalog, runtime, change, message):
    manifest = catalog / GEMMA / runtime
    pin = yaml.safe_load(manifest.read_text())
    if "source" in change:
        change = {"source": pin["source"] | change["source"]}
    manifest.write_text(yaml.safe_dump(pin | change))

    result = run_build(catalog, check=False)
    assert result.returncode == 1
    assert message in result.stderr


def test_runtime_coverage_lists_per_model_pins_without_fetching(catalog):
    for cache in (RECIPE_CACHE, SGLANG_CACHE, NIM_CACHE):
        shutil.rmtree(catalog / cache)

    result = run_build(catalog, "--coverage")

    assert "| Model | vllm | sglang | nim |" in result.stdout
    assert "| google/gemma-4-26b-a4b-it | configured | 2026-12-09 | 2.1.7 (vllm) |" in result.stdout
    assert "| meta-models/muse-glimmer-30b | configured | 2026-12-09 | 2.1.7 (sglang) |" in result.stdout
    assert "| microsoft/phi-4-mini-instruct | configured | missing | 1.12 (vllm) |" in result.stdout
    assert "2.1.5-mistral-large-4 (shared experimental) (backend absent)" in result.stdout


@pytest.mark.parametrize(
    ("active", "inactive"),
    [(SGLANG_PIN, "2026-12-10.yaml"), (NIM_PIN, "2.1.8.yaml")],
)
def test_secondary_runtimes_use_only_the_active_pin(catalog, active, inactive):
    manifest = catalog / GEMMA / active
    manifest.with_name(inactive).write_text("[invalid offline snapshot\n")

    run_build(catalog)
    run_build(catalog, "--check", "--provenance")
    assert f"{Path(inactive).stem} (inactive)" in run_build(catalog, "--coverage").stdout

    manifest.unlink()
    result = run_build(catalog, check=False)
    assert result.returncode == 1
    assert f"{GEMMA / active}: missing active {active.parent} file" in result.stderr


@pytest.mark.parametrize(
    ("backend", "message"),
    [
        pytest.param(None, "missing fields ['inferenceBackend']", id="missing-field"),
        pytest.param(42, "inferenceBackend must be a nonempty string", id="non-text-value"),
    ],
)
def test_nim_requires_a_backend_value_or_explicit_null(catalog, backend, message):
    manifest = catalog / GEMMA / NIM_PIN
    pin = yaml.safe_load(manifest.read_text())
    profile = pin["serve"]["choices"][0]
    if backend is None:
        del profile["inferenceBackend"]
    else:
        profile["inferenceBackend"] = backend
    manifest.write_text(yaml.safe_dump(pin))

    result = run_build(catalog, "--coverage", check=False)

    assert result.returncode == 1
    assert message in result.stderr


def test_runtime_id_must_match_nim_repository(catalog):
    checkpoint = catalog / GEMMA / "huggingface.yaml"
    checkpoint.write_text(checkpoint.read_text().replace(
        "ngc_nim: nim/google/gemma-4-26b-a4b-it", "ngc_nim: nim/google/gemma-4-31b-it",
    ))

    result = run_build(catalog, check=False)
    assert result.returncode == 1
    assert "NIM repo must match ids.ngc_nim" in result.stderr


def test_coverage_uses_dates_only_to_break_equal_rank_parser_conflicts(catalog):
    entry = catalog / GEMMA
    recipe_file = entry / SNAPSHOT_PIN
    cookbook_file = entry / SGLANG_PIN
    cookbook = yaml.safe_load(cookbook_file.read_text())
    cookbook["version"] = "2027-01-06"
    cookbook["source"].update(upstream_commit_date="2027-01-05", retrieved="2027-01-06")
    cookbook["serve"]["choices"][0]["reasoningParser"] = "cookbook_parser"
    cookbook_file = cookbook_file.rename(cookbook_file.with_name("2027-01-06.yaml"))
    cookbook_file.write_text(yaml.safe_dump(cookbook))
    metadata = entry / "armada.yaml"
    armada = yaml.safe_load(metadata.read_text())
    armada["runtimes"]["sglang"]["active"] = cookbook_file.stem
    metadata.write_text(yaml.safe_dump(armada))

    report = run_build(catalog, "--coverage").stdout
    assert "reasoningParser: selected 'cookbook_parser' (recipe)" in report
    assert "reasoningParser: conflict 'gemma4' (recipe)" in report
    assert f"{cookbook_file.relative_to(catalog)} (upstream 2027-01-05, retrieved 2027-01-06" in report

    recipe = yaml.safe_load(recipe_file.read_text())
    recipe["launched_on"] = [{
        "source": "fixture launch log", "date": "2026-12-01", "version": "nightly",
        "settings": {"reasoningParser": "launch_parser"},
    }]
    recipe_file.write_text(yaml.safe_dump(recipe))
    report = run_build(catalog, "--coverage").stdout
    assert "reasoningParser: selected 'launch_parser' (exact checkpoint launch test)" in report
    assert "reasoningParser: conflict 'cookbook_parser' (recipe)" in report
    assert "reasoningParser: conflict 'gemma4' (recipe)" in report
    run_build(catalog)
    path = entry / "provenance" / f"{ACTIVE_SNAPSHOT}.yaml"
    provenance = yaml.safe_load(path.read_text())
    assert [row["value"] for row in provenance["servingEvidence"]["reasoningParser"]] == [
        "launch_parser", "cookbook_parser", "gemma4",
    ]
    assert provenance["v1Serving"]["reasoningParser"]["value"] == "gemma4"


@pytest.mark.parametrize("org", RESERVED_ORGS)
def test_build_reserves_output_and_knowledge_names(catalog, org):
    reserved = catalog / MODELS / org / "gemma-4-26b-a4b-it"
    shutil.copytree(catalog / GEMMA, reserved)
    result = run_build(catalog, check=False)
    assert result.returncode == 1
    assert "reserved organization directory contains model sources" in result.stderr


def test_build_rejects_folder_that_disagrees_with_checkpoint_id(catalog):
    entry = catalog / GEMMA
    entry.rename(entry.with_name("same-model-different-name"))
    result = run_build(catalog, check=False)
    assert result.returncode == 1
    assert "folder must match the lowercased Hugging Face repo" in result.stderr


@pytest.mark.parametrize(
    ("name", "message"),
    [
        ("../escaped.yaml", "must be a plain YAML basename"),
        ("GEMMA-4-12B-IT.yaml", "is also used by"),
    ],
)
def test_build_rejects_unsafe_or_duplicate_output_filenames(catalog, name, message):
    source = catalog / GEMMA / "armada.yaml"
    patch = source.read_text().replace("catalog_filename: gemma-4-26b-a4b-it.yaml", f"catalog_filename: {name}")
    source.write_text(patch)
    result = run_build(catalog, check=False)
    assert result.returncode == 1
    assert message in result.stderr
    assert not (catalog / "models/v1").exists()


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
    filename = "phi-4-mini-instruct.yaml"
    entry = catalog / PHI
    hf = entry / "huggingface.yaml"
    hf.write_text(hf.read_text().replace("max_position_embeddings: 131072", "max_position_embeddings: 65536"))
    upstream = entry / SNAPSHOT_PIN
    pin = yaml.safe_load(upstream.read_text())
    cache = catalog / RECIPE_CACHE
    raw = (cache / f"{pin['sha256']}.yaml").read_bytes().replace(b'title: "Phi-4"', b'title: "Phi-4 test"')
    pin["sha256"] = sha256(raw).hexdigest()
    (cache / f"{pin['sha256']}.yaml").write_bytes(raw)
    result = run_build(catalog, check=False)
    assert result.returncode == 1
    assert "recommendations or their sources differ" in result.stderr

    pin["recommendations"]["maxPositionEmbeddings"] = 65536
    upstream.write_text(yaml.safe_dump(pin, sort_keys=False))
    armada = entry / "armada.yaml"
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
    missing = QWEN / SNAPSHOT_PIN
    (catalog / missing).unlink()
    result = run_build(catalog, check=False)
    assert result.returncode == 1
    assert str(missing) in result.stderr
    assert not (catalog / "models/v1").exists()


@pytest.mark.parametrize("corrupt", [False, True])
def test_build_reports_missing_or_corrupt_recipe_cache(catalog, corrupt):
    pin = yaml.safe_load((catalog / GEMMA / SNAPSHOT_PIN).read_text())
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
    manifest = catalog / GEMMA / SNAPSHOT_PIN
    pin = yaml.safe_load(manifest.read_text())
    (catalog / RECIPE_CACHE / f"{pin['sha256']}.yaml").unlink()
    target = pin["source"] if field in {"repo", "commit"} else pin
    target[field] = value
    manifest.write_text(yaml.safe_dump(pin, sort_keys=False))

    result = run_build(catalog, check=False)

    assert result.returncode == 1
    assert message in result.stderr


def test_build_fetches_and_caches_a_valid_pinned_recipe(catalog, monkeypatch):
    manifest = catalog / GEMMA / SNAPSHOT_PIN
    pin = yaml.safe_load(manifest.read_text())
    cached = catalog / RECIPE_CACHE / f"{pin['sha256']}.yaml"
    raw = cached.read_bytes()
    cached.unlink()

    def fetch(url):
        assert url == f"https://raw.githubusercontent.com/vllm-project/vllm/{pin['source']['commit']}/{pin['path']}"
        return raw

    monkeypatch.setattr("build_models.fetch_recipe", fetch)
    run_build(catalog)

    assert cached.read_bytes() == raw


@pytest.mark.parametrize(
    "relative",
    [
        Path("models"),
        GEMMA.parent,
        GEMMA,
        GEMMA / "armada.yaml",
        GEMMA / "huggingface.yaml",
        GEMMA / "vllm",
        GEMMA / SNAPSHOT_PIN,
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
    message = "expected a regular catalog directory" if relative == MODELS else "path resolves outside"
    assert message in result.stderr


@pytest.mark.parametrize("has_target", [True, False])
def test_build_rejects_cache_file_symlink_outside_cache(catalog, has_target):
    manifest = catalog / GEMMA / SNAPSHOT_PIN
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
    source = catalog / GEMMA / "armada.yaml"
    with source.open("a", encoding="utf-8") as stream:
        stream.write("\nunexpected: !!python/object:builtins.object {}\n")

    result = run_build(catalog, check=False)

    assert result.returncode == 1
    assert "could not determine a constructor" in result.stderr
    assert not (catalog / "models/v1").exists()


@pytest.mark.parametrize(
    ("source", "section", "field", "scalar"),
    [
        ("armada.yaml", "catalog", "tags", "chat"),
        (SNAPSHOT_PIN, "serve", "dType", "auto"),
    ],
)
def test_build_rejects_scalar_where_list_is_required(catalog, source, section, field, scalar):
    path = catalog / GEMMA / source
    data = yaml.safe_load(path.read_text())
    data[section][field] = scalar
    path.write_text(yaml.safe_dump(data, sort_keys=False))

    result = run_build(catalog, check=False)
    assert result.returncode == 1
    assert f"{field} must be a list" in result.stderr
    assert not (catalog / "models/v1").exists()


def test_snapshot_coverage_classifies_entries_and_fails_only_for_targeted_missing(catalog):
    snapshot = "2026-12-15"
    snapshot_file = f"vllm/{snapshot}.yaml"
    manifest = catalog / GEMMA / snapshot_file
    pin = yaml.safe_load((catalog / GEMMA / SNAPSHOT_PIN).read_text())
    pin["snapshot_date"] = snapshot
    pin["source"]["retrieved"] = snapshot
    manifest.write_text(yaml.safe_dump(pin))
    unsupported = catalog / PHI / snapshot_file
    unsupported.write_text("unsupported: true\nreason: Serving requires a runtime fix.\n")
    armada = catalog / QWEN / "armada.yaml"
    data = yaml.safe_load(armada.read_text())
    data["targeted_snapshots"] = [snapshot]
    armada.write_text(yaml.safe_dump(data))
    shutil.rmtree(catalog / RECIPE_CACHE)

    result = run_build(catalog, "--snapshot", snapshot, "--coverage", check=False)

    assert result.returncode == 1
    assert f"vLLM snapshot {snapshot}" in result.stdout
    assert "Configured (1):\n  google/gemma-4-26b-a4b-it\n" in result.stdout
    assert "Unsupported (1):\n  microsoft/phi-4-mini-instruct: Serving requires a runtime fix.\n" in result.stdout
    assert "  qwen/qwen3.8-27b (targeted)\n" in result.stdout
    assert "  qwen/qwen3.5-4b (optional)\n" in result.stdout
    assert not (catalog / "models/v1").exists()
    assert not (catalog / RECIPE_CACHE).exists()

    (armada.parent / snapshot_file).write_text("unsupported: true\nreason: Serving support is pending.\n")
    run_build(catalog, "--snapshot", snapshot, "--coverage")


def test_release_coverage_rejects_unsupported_without_a_reason(catalog):
    (catalog / GEMMA / SNAPSHOT_PIN).write_text("unsupported: true\nreason: ' '\n")
    result = run_build(catalog, "--coverage", check=False)
    assert result.returncode == 1
    assert "nonempty reason" in result.stderr


def test_coverage_rejects_snapshot_path_traversal(catalog):
    result = run_build(catalog, "--snapshot", "../../armada", "--coverage", check=False)
    assert result.returncode == 2
    assert "--snapshot must be a valid YYYY-MM-DD date" in result.stderr


def test_legacy_release_alias_selects_active_snapshots(catalog):
    active = run_build(catalog, "--coverage")
    legacy = run_build(catalog, "--release", "v0.34.0", "--coverage")
    assert legacy.stdout == active.stdout


@pytest.mark.parametrize("filename", ["v0.34.0.yaml", "2026-02-30.yaml"])
def test_vllm_rejects_a_filename_without_a_valid_date(catalog, filename):
    manifest = catalog / GEMMA / SNAPSHOT_PIN
    shutil.copyfile(manifest, manifest.with_name(filename))
    result = run_build(catalog, "--coverage", check=False)
    assert result.returncode == 1
    assert "vLLM filename must be a valid YYYY-MM-DD date" in result.stderr


def test_vllm_launched_on_entries_need_a_source(catalog):
    manifest = catalog / GEMMA / SNAPSHOT_PIN
    pin = yaml.safe_load(manifest.read_text())
    pin["launched_on"] = [{"date": ACTIVE_SNAPSHOT, "runtime": "vLLM", "version": "nightly"}]
    manifest.write_text(yaml.safe_dump(pin))
    result = run_build(catalog, "--coverage", check=False)
    assert result.returncode == 1
    assert "missing fields ['source']" in result.stderr


def test_check_warns_about_old_retrieval_dates_without_failing(catalog, monkeypatch):
    monkeypatch.setattr("build_models.SOURCE_MAX_AGE_DAYS", 30)
    manifest = catalog / GEMMA / "vllm/2020-01-01.yaml"
    pin = yaml.safe_load((catalog / GEMMA / SNAPSHOT_PIN).read_text())
    pin["snapshot_date"] = pin["source"]["retrieved"] = manifest.stem
    manifest.write_text(yaml.safe_dump(pin))
    armada = catalog / GEMMA / "armada.yaml"
    values = yaml.safe_load(armada.read_text())
    values["runtimes"]["vllm"]["active"] = manifest.stem
    armada.write_text(yaml.safe_dump(values))
    run_build(catalog)
    result = run_build(catalog, "--check")
    assert f"{manifest.relative_to(catalog)}: source retrieved 2020-01-01 is older than 30 days" in result.stderr


def test_quantized_variant_requires_a_base_entry(catalog):
    variant = catalog / MODELS / "redhatai/gemma-4-26b-a4b-it-fp8"
    base = catalog / GEMMA
    shutil.copytree(base, variant)
    metadata = variant / "armada.yaml"
    armada = yaml.safe_load(metadata.read_text())
    armada["catalog_filename"] = "gemma-4-26b-a4b-it-fp8.yaml"
    armada["base_model"] = "google/gemma-4-26B-A4B-it"
    repo = "RedHatAI/gemma-4-26B-A4B-it-fp8"
    for runtime in ("sglang", "nim"):
        shutil.rmtree(variant / runtime)
        del armada["runtimes"][runtime]
    metadata.write_text(yaml.safe_dump(armada, sort_keys=False))
    checkpoint = variant / "huggingface.yaml"
    checkpoint.write_text(
        checkpoint.read_text().replace("repo: google/gemma-4-26B-A4B-it", f"repo: {repo}", 1)
        .replace(
            "  huggingface: google/gemma-4-26B-A4B-it\n  ngc_nim: nim/google/gemma-4-26b-a4b-it",
            f"  huggingface: {repo}",
            1,
        )
        + "  quantization_config:\n    quant_method: fp8\n"
    )
    manifest = variant / SNAPSHOT_PIN
    pin = yaml.safe_load(manifest.read_text())
    raw = yaml.safe_dump({"model": {"model_id": repo}}).encode("utf-8")
    pin["sha256"] = sha256(raw).hexdigest()
    pin["serve"] = {"dType": ["auto"]}
    pin.pop("variant", None)
    hf = yaml.safe_load(checkpoint.read_text())
    settings, sources = recipe_recommendations(
        yaml.safe_load(raw), None, repo, hf["content"], pin["path"], pin["source"]["commit"],
    )
    pin.update(upstream={}, recommendations=settings, recommendation_sources=sources)
    manifest.write_text(yaml.safe_dump(pin))
    (catalog / RECIPE_CACHE / f"{pin['sha256']}.yaml").write_bytes(raw)

    run_build(catalog)
    output = catalog / "models/v1"
    assert (output / f"{base.name}.yaml").is_file()
    quantized = yaml.safe_load((output / f"{variant.name}.yaml").read_text())
    assert quantized["modelId"] == repo
    assert quantized["modelProvider"] == "Google"
    assert quantized["logoUrl"] == yaml.safe_load((output / f"{base.name}.yaml").read_text())["logoUrl"]
    assert quantized["metadata"]["hfConfig"]["content"]["quantization_config"]["quant_method"] == "fp8"
    assert "base_model" not in quantized

    metadata.write_text(metadata.read_text().replace("base_model: google/gemma-4-26B-A4B-it", "base_model: fixture/missing-base"))
    result = run_build(catalog, check=False)
    assert result.returncode == 1
    assert "base_model 'fixture/missing-base' must name another model in the catalog" in result.stderr


def test_build_skips_a_configured_draft(catalog):
    draft = catalog / GEMMA
    metadata = draft / "armada.yaml"
    metadata.write_text("status: draft\n" + metadata.read_text())

    configured = run_build(catalog, "--coverage").stdout.split("Unsupported", 1)[0]
    assert "  google/gemma-4-26b-a4b-it\n" in configured
    run_build(catalog)

    assert not (catalog / "models/v1/gemma-4-26b-a4b-it.yaml").exists()
    run_build(catalog, "--check")


@pytest.mark.parametrize("has_recipe", [True, False])
def test_build_refuses_research_required_drafts(catalog, has_recipe):
    draft = catalog / GEMMA
    metadata = draft / "armada.yaml"
    metadata.write_text("status: draft\nresearch_required: true\n" + metadata.read_text())
    if not has_recipe:
        (draft / SNAPSHOT_PIN).unlink()

    result = run_build(catalog, "--coverage")
    assert "Research required (1):\n  google/gemma-4-26b-a4b-it: new architecture, needs research" in result.stdout
    assert "Missing (0):" in result.stdout

    result = run_build(catalog, check=False)
    assert result.returncode == 1
    assert "cannot publish models/google/gemma-4-26b-a4b-it: new architecture, needs research" in result.stderr
    assert not (catalog / "models/v1").exists()


def test_build_writes_and_checks_per_field_provenance(catalog):
    trace = catalog / GEMMA / "provenance" / f"{ACTIVE_SNAPSHOT}.yaml"
    run_build(catalog)
    assert trace.exists()
    trace.unlink()

    result = run_build(catalog, "--check", "--provenance", check=False)
    assert result.returncode == 1
    assert f"missing output: {trace.relative_to(catalog)}" in result.stdout
    assert not trace.exists()

    run_build(catalog, "--provenance")
    provenance = yaml.safe_load(trace.read_text())
    assert provenance["inputs"]["huggingface"] == str(GEMMA / "huggingface.yaml")
    assert provenance["inputs"]["vllm"] == str(GEMMA / SNAPSHOT_PIN)
    assert provenance["fieldSources"]["source.revision"] == "huggingface.revision"
    assert provenance["fieldSources"]["dType"] == "vllm.serve.dType"
    assert provenance["fieldSources"]["description"] == "armada.catalog.description"
    assert provenance["fieldSources"]["modelProvider"] == f"{ORGANIZATIONS}#google.modelProvider"
    assert provenance["fieldSources"]["logoUrl"] == f"{ORGANIZATIONS}#google.logoUrl"
    assert provenance["fieldSources"]["config.reasoningParser"] == "vllm.recipe parser flags"
    assert provenance["v1Serving"]["reasoningParser"]["source"]["upstream_commit_date"] == "2026-11-14"
    parsers = provenance["servingEvidence"]["reasoningParser"]
    assert [(row["source"]["file"], row["source"]["retrieved"]) for row in parsers] == [
        (str(GEMMA / SGLANG_PIN), SGLANG_PIN.stem),
        (str(GEMMA / SNAPSHOT_PIN), ACTIVE_SNAPSHOT),
    ]
    positions = provenance["servingEvidence"]["maxPositionEmbeddings"]
    assert positions[0]["value"] == 262144
    assert positions[0]["signal"] == "checkpoint config"
    assert positions[0]["source"]["file"] == str(GEMMA / "huggingface.yaml")
    assert positions[0]["source"]["evidence"] == "../huggingface.yaml#content.text_config.max_position_embeddings"
    assert provenance["servingEvidence"]["recipeContextLength"][0]["value"] == 131072
    run_build(catalog, "--check", "--provenance")


def test_build_rejects_provenance_directory_symlink(catalog):
    outside = catalog / "outside"
    (catalog / GEMMA / "provenance").symlink_to(outside, target_is_directory=True)
    result = run_build(catalog, "--provenance", check=False)

    assert result.returncode == 1
    assert "path resolves outside" in result.stderr
    assert not outside.exists()
    assert not (catalog / "models/v1").exists()


def test_check_reports_a_stale_provenance_map(catalog):
    run_build(catalog, "--provenance")
    trace = catalog / GEMMA / "provenance" / f"{ACTIVE_SNAPSHOT}.yaml"
    old_content = trace.read_bytes()
    (catalog / GEMMA / SNAPSHOT_PIN).write_text("unsupported: true\nreason: Serving support is pending.\n")
    (catalog / f"models/v1/{GEMMA.name}.yaml").unlink()

    run_build(catalog, "--check")
    result = run_build(catalog, "--check", "--provenance", check=False)

    assert result.returncode == 1
    assert f"stale output: {trace.relative_to(catalog)}" in result.stdout
    assert trace.read_bytes() == old_content


def test_root_is_not_a_command_line_option(tmp_path):
    result = run_build(tmp_path, "--root", str(tmp_path), check=False)
    assert result.returncode == 2
    assert "unrecognized arguments: --root" in result.stderr
