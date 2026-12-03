import re
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib

import yaml
from PIL import Image

import train as train_entry


ROOT = Path(__file__).resolve().parents[1]


def test_readme_local_links_exist() -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for target in re.findall(r"\]\(([^)]+)\)", readme):
        if "://" not in target and not target.startswith("#"):
            assert (ROOT / target.split("#")[0]).exists(), target
    assert "python train.py --base-method pascl" in readme
    assert "python train.py --base-method cocl" in readme
    assert "python evaluate.py --run-dir" in readme


def test_citation_and_license_are_packaged() -> None:
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    assert (ROOT / project["license"]["file"]).is_file()
    assert (ROOT / "NOTICE").is_file()
    assert (ROOT / "THIRD_PARTY_LICENSES.md").is_file()
    citation = yaml.safe_load((ROOT / "CITATION.cff").read_text(encoding="utf-8"))
    assert citation["preferred-citation"]["year"] == 2027
    assert [author["family-names"] for author in citation["authors"]] == ["Zhang", "Cheung", "Peng", "Zhao"]
    bib = (ROOT / "CITATION.bib").read_text(encoding="utf-8").strip()
    assert bib in (ROOT / "README.md").read_text(encoding="utf-8")


def test_source_has_no_local_user_paths() -> None:
    personal_path = re.compile(
        r"(?:[A-Z]:[\\/](?:Users|Documents and Settings)[\\/][^\\/]+|/(?:home|Users)/[^/]+)",
        re.IGNORECASE,
    )
    for directory in (ROOT / "asymood", ROOT / "configs"):
        for path in directory.rglob("*"):
            if path.suffix in {".py", ".yaml"}:
                assert not personal_path.search(path.read_text(encoding="utf-8")), path


def test_training_cli_has_only_the_public_options() -> None:
    destinations = {action.dest for action in train_entry.build_parser()._actions if action.dest != "help"}
    assert destinations == {
        "base_method", "dataset", "data_root", "output_root", "run_name",
        "components", "config", "resume", "device", "seed", "workers",
        "ehno_radius", "edft_radius",
    }


def test_release_figure_has_no_embedded_metadata() -> None:
    with Image.open(ROOT / "assets" / "asymood-framework.png") as figure:
        assert figure.info == {}
        assert not figure.getexif()
