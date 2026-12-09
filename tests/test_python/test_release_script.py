import importlib.util
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def _release_module():
    path = ROOT / "scripts" / "release.py"
    spec = importlib.util.spec_from_file_location("release_script", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_release_commits_and_tags_version_without_changelog(tmp_path, monkeypatch):
    release = _release_module()
    monkeypatch.setattr(release, "REPO_ROOT", tmp_path)
    version = tmp_path / "env_stableretro_turbo" / "VERSION.txt"
    version.parent.mkdir()
    version.write_text("1.0.1.post1\n")
    for args in (
        ["init", "-q"],
        ["config", "user.name", "Release test"],
        ["config", "user.email", "release-test@example.invalid"],
    ):
        subprocess.run(["git", *args], cwd=tmp_path, check=True)

    tag = release.create_commit_and_tag("1.0.1.post1")

    assert tag == "v1.0.1.post1"
    committed = subprocess.check_output(
        ["git", "show", f"{tag}:env_stableretro_turbo/VERSION.txt"],
        cwd=tmp_path,
        text=True,
    )
    assert committed.strip() == "1.0.1.post1"
    assert not (tmp_path / "CHANGES.md").exists()
