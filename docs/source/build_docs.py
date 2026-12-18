import os
import shutil
import subprocess
from pathlib import Path


def _run(cmd: list[str], *, cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd,
        cwd=cwd,
        check=True,
        text=True,
        stdout=subprocess.PIPE if cmd[0] == "git" and cmd[1] == "tag" else None,
    )


def _resolve_shared_ref(repo_root: Path) -> str:
    for ref in ("origin/develop", "develop"):
        probe = subprocess.run(
            ["git", "rev-parse", "--verify", "--quiet", ref],
            cwd=repo_root,
            capture_output=True,
            text=True,
        )
        if probe.returncode == 0:
            return ref
    raise RuntimeError(
        "Could not resolve 'origin/develop' or 'develop'. "
        "Fetch origin/develop before running build_docs.py."
    )


def build_doc(version: str, language: str, tag: str, repo_root: Path, shared_ref: str) -> None:
    print(f"================= Will try to build for {(version, language, tag)} ================")
    os.environ["current_version"] = version
    os.environ["SOURCEDIR"] = "source"
    os.environ["BUILDDIR"] = "build"
    os.environ["current_language"] = language

    _run(["git", "checkout", "-f", "--detach", tag], cwd=repo_root)
    _run(["git", "clean", "-fd", "-e", "pages", "-e", "build"], cwd=repo_root)
    _run(
        ["git", "checkout", shared_ref, "--", "source/conf.py", "source/versions.yaml"],
        cwd=repo_root,
    )
    _run(["make", "html"], cwd=repo_root / "docs")


def move_dir(src: Path, dst: Path) -> None:
    print(f"Moving from {src} to {dst}")
    dst.mkdir(parents=True, exist_ok=True)
    if not src.exists():
        raise FileNotFoundError(f"Expected built docs directory does not exist: {src}")

    for item in src.iterdir():
        target = dst / item.name
        if target.exists():
            if target.is_dir():
                shutil.rmtree(target)
            else:
                target.unlink()
        shutil.move(str(item), str(target))


def _get_filtered_tags(repo_root: Path) -> list[str]:
    result = subprocess.run(
        ["git", "tag", "--sort=v:refname"],
        cwd=repo_root,
        check=True,
        capture_output=True,
        text=True,
    )
    excluded_exact = {f"v0.5.{i}" for i in range(8)}
    tags: list[str] = []
    for raw in result.stdout.splitlines():
        tag = raw.strip()
        if not tag:
            continue
        if tag.startswith(("v0.1.", "v0.2.", "v0.3.", "v0.4.")):
            continue
        if tag in excluded_exact:
            continue
        tags.append(tag)
    return tags


if __name__ == "__main__":
    docs_dir = Path(__file__).resolve().parent.parent
    repo_root = docs_dir.parent

    os.environ["build_all_docs"] = str(True)
    os.environ["pages_root"] = "https://spjuhel.github.io/BoARIO"

    # Ensure remote tracking refs and tags are available when run from CI
    subprocess.run(
        ["git", "fetch", "origin", "--tags", "--force"],
        cwd=repo_root,
        check=False,
    )

    shared_ref = _resolve_shared_ref(repo_root)
    tags = _get_filtered_tags(repo_root)
    print(f"Found following tags to build: {tags}")

    build_doc("stable", "en", "origin/main", repo_root, shared_ref)
    move_dir(docs_dir / "build/html", docs_dir / "pages")

    build_doc("latest", "en", shared_ref, repo_root, shared_ref)
    move_dir(docs_dir / "build/html", docs_dir / "pages/develop")

    for tag in tags:
        build_doc(tag[1:], "en", tag, repo_root, shared_ref)
        move_dir(docs_dir / "build/html", docs_dir / "pages" / tag[1:] / "en")
