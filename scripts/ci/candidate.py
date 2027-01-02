from __future__ import annotations

import argparse
import hashlib
import json
import os
import runpy
import subprocess
import sys
import tarfile
import tempfile
import tomllib
import zipfile
from collections import Counter
from email.message import Message
from email.parser import BytesParser
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1


class _ReportSnapshot:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.data = path.read_bytes()

    def read_bytes(self) -> bytes:
        return self.data

    def __str__(self) -> str:
        return str(self.path)


def validate_audit(report: Path, requirements: Path, policy: Path) -> bool:
    from packaging.requirements import Requirement
    from packaging.utils import canonicalize_name
    from packaging.version import Version

    snapshot = _ReportSnapshot(report)
    findings = runpy.run_path(str(policy))["read_report"](snapshot)
    expected = Counter()
    for line in requirements.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        requirement = Requirement(line)
        if requirement.marker is not None and not requirement.marker.evaluate():
            continue
        pins = list(requirement.specifier)
        if requirement.url or len(pins) != 1 or pins[0].operator != "==":
            raise ValueError(f"audit inventory must contain exact versions: {line}")
        expected[(canonicalize_name(requirement.name), Version(pins[0].version))] += 1
    actual = Counter(
        (canonicalize_name(dependency["name"]), Version(dependency["version"]))
        for dependency in json.loads(snapshot.data)["dependencies"]
    )
    if not expected or expected != actual:
        raise ValueError(f"audit package coverage differs from exported inventory: {requirements}")
    print(json.dumps({"packages": sum(expected.values()), "findings": len(findings)}))
    return bool(findings)


def freeze_requirements(
    destination: Path,
    python: str,
    *,
    exclude_project: bool = False,
    include: tuple[str, ...] = (),
) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if include:
        inventory = subprocess.check_output(
            [
                "uv",
                "run",
                "--no-project",
                "--python",
                python,
                "python",
                "-I",
                "-c",
                "from importlib.metadata import distribution\n"
                "import sys\n"
                "from packaging.requirements import Requirement\n"
                "from packaging.utils import canonicalize_name\n"
                "pending = [Requirement(value) for value in sys.argv[1:]]\n"
                "visited, versions = set(), {}\n"
                "while pending:\n"
                "    requirement = pending.pop()\n"
                "    name = canonicalize_name(requirement.name)\n"
                "    key = (name, frozenset(requirement.extras))\n"
                "    installed = distribution(name)\n"
                "    if not requirement.specifier.contains(installed.version):\n"
                "        raise ValueError(f'installed {name} does not satisfy {requirement}')\n"
                "    if key in visited:\n"
                "        continue\n"
                "    visited.add(key)\n"
                "    versions[name] = installed.version\n"
                "    for value in installed.requires or []:\n"
                "        dependency = Requirement(value)\n"
                "        if dependency.marker is None or any(\n"
                "            dependency.marker.evaluate({'extra': extra})\n"
                "            for extra in {'', *requirement.extras}\n"
                "        ):\n"
                "            pending.append(dependency)\n"
                "for name, version in sorted(versions.items()):\n"
                "    print(f'{name}=={version}')\n",
                *include,
            ],
            text=True,
        )
        if exclude_project:
            inventory = "".join(
                line
                for line in inventory.splitlines(keepends=True)
                if not line.startswith("ml4t-models==")
            )
        destination.write_text(inventory, encoding="utf-8")
        return
    inventory = subprocess.check_output(
        [
            "uv",
            "pip",
            "freeze",
            "--python",
            python,
            *(["--exclude", "ml4t-models"] if exclude_project else []),
        ],
        text=True,
    )
    destination.write_text(inventory, encoding="utf-8")


def _record_build_inventory(destination: Path, environment: str) -> None:
    status, diagnostic = 0, ""
    try:
        freeze_requirements(destination, environment)
    except (subprocess.CalledProcessError, OSError) as error:
        status = error.returncode if isinstance(error, subprocess.CalledProcessError) else 2
        diagnostic = f"{error}\n"
        print(f"Build inventory failed: {destination}: {error}", file=sys.stderr)
    destination.with_suffix(".stderr").write_text(diagnostic, encoding="utf-8")
    destination.with_suffix(".status").write_text(f"{status}\n", encoding="utf-8", newline="\n")


def install_requirements(python: str, requirements: list[str]) -> None:
    environment = {
        name: value
        for name, value in os.environ.items()
        if not name.startswith(("UV_", "PIP_", "PYTHON"))
    }
    with tempfile.TemporaryDirectory(prefix=".ci-resolver-", dir=Path.cwd()) as directory:
        subprocess.run(
            [
                "uv",
                "--no-config",
                "--cache-dir",
                directory,
                "pip",
                "install",
                "--python",
                python,
                "--no-build",
                "--no-sources",
                "--default-index",
                "https://pypi.org/simple",
                "--index-strategy",
                "first-index",
                "--resolution",
                "highest",
                "--upgrade",
                *requirements,
            ],
            env=environment,
            check=True,
        )


def _install_build_requirements(
    source: Path, environment: str, requirements: Path, target: str
) -> None:
    metadata = tomllib.loads((source / "pyproject.toml").read_text(encoding="utf-8"))
    declared = metadata["build-system"]["requires"]
    requirements.write_text("\n".join(["pyproject-hooks", *declared]) + "\n")
    install = ["-r", str(requirements)]
    install_requirements(environment, install)
    _record_build_inventory(
        requirements.with_name(f"build-{target}-hook-requirements.txt"), environment
    )
    hook_requirements = requirements.with_name(f"build-{target}-requirements.json")
    subprocess.run(
        [
            "uv",
            "run",
            "--no-project",
            "--python",
            environment,
            "python",
            "-c",
            "import json, sys, tomllib\n"
            "from pathlib import Path\n"
            "from pyproject_hooks import BuildBackendHookCaller\n"
            "build = tomllib.loads(Path('pyproject.toml').read_text())['build-system']\n"
            "backend = BuildBackendHookCaller('.', build['build-backend'], "
            "backend_path=build.get('backend-path'))\n"
            "hook = getattr(backend, 'get_requires_for_build_' + sys.argv[1])\n"
            "Path(sys.argv[2]).write_text(json.dumps(hook({})))\n",
            target,
            str(hook_requirements),
        ],
        cwd=source,
        check=True,
    )
    additional = json.loads(hook_requirements.read_text(encoding="utf-8"))
    requirements.write_text(requirements.read_text(encoding="utf-8") + "\n".join(additional) + "\n")
    install_requirements(environment, install)


def build(candidate_dir: Path, python: str, *, wheel_only: bool = False) -> None:
    """Replace candidate artifacts and retain phase-specific build dependency inventories."""
    candidate_dir = candidate_dir.resolve()
    candidate_dir.mkdir(parents=True, exist_ok=True)
    source = Path.cwd()
    targets = ("wheel",) if wheel_only else ("sdist", "wheel")
    for target in targets:
        profile = "build-sdist" if target == "sdist" else "build"
        for name in (profile, f"build-{target}-hook"):
            inventory = candidate_dir / f"{name}-requirements.txt"
            inventory.with_suffix(".stderr").write_text(
                "Build inventory has not been produced for this attempt.\n", encoding="utf-8"
            )
            inventory.with_suffix(".status").write_text("2\n", encoding="utf-8", newline="\n")
    artifacts = candidate_dir / "dist"
    artifacts.mkdir(exist_ok=True)
    for path in artifacts.iterdir():
        if path.name.endswith((".whl", ".tar.gz")) and path.is_file():
            path.unlink()
    with tempfile.TemporaryDirectory(prefix=".venv-build-", dir=candidate_dir.parent) as directory:
        for target in targets:
            environment = str(Path(directory) / target)
            profile = "build-sdist" if target == "sdist" else "build"
            requirements = candidate_dir / f"{profile}-requirements.in"
            subprocess.run(["uv", "venv", "--python", python, environment], check=True)
            try:
                _install_build_requirements(source, environment, requirements, target)
                subprocess.run(
                    [
                        "uv",
                        "build",
                        f"--{target}",
                        "--no-build-isolation",
                        "--python",
                        environment,
                        "--out-dir",
                        str(artifacts),
                        str(source),
                    ],
                    check=True,
                )
            finally:
                _record_build_inventory(candidate_dir / f"{profile}-requirements.txt", environment)
            if target == "sdist":
                (sdist,) = (candidate_dir / "dist").glob("*.tar.gz")
                extracted = Path(directory) / "source"
                with tarfile.open(sdist, "r:gz") as archive:
                    archive.extractall(extracted, filter="data")
                (source,) = extracted.iterdir()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _distribution_files(candidate_dir: Path) -> tuple[Path, Path]:
    dist_dir = candidate_dir / "dist"
    wheels = tuple(dist_dir.glob("*.whl"))
    sdists = tuple(dist_dir.glob("*.tar.gz"))
    if len(wheels) != 1 or len(sdists) != 1:
        raise ValueError(
            f"candidate must contain one wheel and one sdist, found {len(wheels)} and {len(sdists)}"
        )
    return wheels[0], sdists[0]


def _wheel_metadata(wheel: Path) -> Message:
    with zipfile.ZipFile(wheel) as archive:
        metadata_names = [
            name for name in archive.namelist() if name.endswith(".dist-info/METADATA")
        ]
        if len(metadata_names) != 1:
            raise ValueError(f"wheel must contain one METADATA file: {wheel}")
        return BytesParser().parsebytes(archive.read(metadata_names[0]))


def _identity(metadata: Message, path: Path) -> tuple[str, str]:
    name = metadata.get("Name")
    version = metadata.get("Version")
    if not name or not version:
        raise ValueError(f"distribution metadata is missing Name or Version: {path}")
    return name, version


def _sdist_metadata(sdist: Path) -> Message:
    with tarfile.open(sdist, "r:gz") as archive:
        metadata_members = [
            member
            for member in archive.getmembers()
            if member.name.count("/") == 1 and member.name.endswith("/PKG-INFO")
        ]
        if len(metadata_members) != 1:
            raise ValueError(f"sdist must contain one top-level PKG-INFO file: {sdist}")
        stream = archive.extractfile(metadata_members[0])
        if stream is None:
            raise ValueError(f"cannot read sdist metadata: {sdist}")
        return BytesParser().parsebytes(stream.read())


def _public_metadata(metadata: Message) -> dict[str, Any]:
    project_urls = {}
    for value in metadata.get_all("Project-URL", []):
        label, url = value.split(",", maxsplit=1)
        project_urls[label.strip()] = url.strip()
    return {
        "author_email": metadata.get("Author-email"),
        "classifiers": sorted(metadata.get_all("Classifier", [])),
        "description": metadata.get("Summary"),
        "keywords": sorted(
            keyword.strip() for keyword in (metadata.get("Keywords") or "").split(",") if keyword
        ),
        "license": metadata.get("License-Expression") or metadata.get("License"),
        "maintainer_email": metadata.get("Maintainer-email"),
        "project_urls": project_urls,
        "requires_python": metadata.get("Requires-Python"),
    }


def _artifact_record(path: Path) -> dict[str, str | int]:
    return {"filename": path.name, "sha256": _sha256(path), "size": path.stat().st_size}


def create(candidate_dir: Path, commit_sha: str, git_tree: str) -> None:
    wheel, sdist = _distribution_files(candidate_dir)
    wheel_metadata = _wheel_metadata(wheel)
    sdist_metadata = _sdist_metadata(sdist)
    wheel_identity = _identity(wheel_metadata, wheel)
    sdist_identity = _identity(sdist_metadata, sdist)
    if wheel_identity != sdist_identity:
        raise ValueError(
            f"wheel identity {wheel_identity!r} does not match sdist identity {sdist_identity!r}"
        )
    name, version = wheel_identity
    public_metadata = _public_metadata(wheel_metadata)
    if public_metadata != _public_metadata(sdist_metadata):
        raise ValueError("wheel and sdist public metadata do not match")
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "commit_sha": commit_sha,
        "git_tree": git_tree,
        "name": name,
        "version": version,
        "metadata": public_metadata,
        "artifacts": [_artifact_record(wheel), _artifact_record(sdist)],
    }
    (candidate_dir / "candidate.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _load_manifest(candidate_dir: Path) -> dict[str, Any]:
    value = json.loads((candidate_dir / "candidate.json").read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("candidate manifest must be a JSON object")
    return value


def verify(
    candidate_dir: Path,
    *,
    expected_commit: str | None = None,
    expected_tree: str | None = None,
    expected_tag: str | None = None,
) -> None:
    manifest = _load_manifest(candidate_dir)
    if manifest.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"unsupported candidate schema: {manifest.get('schema_version')!r}")
    if expected_commit is not None and manifest.get("commit_sha") != expected_commit:
        raise ValueError("candidate commit does not match the requested release commit")
    if expected_tree is not None and manifest.get("git_tree") != expected_tree:
        raise ValueError("candidate tree does not match the requested release tree")
    if expected_tag is not None and expected_tag != f"v{manifest.get('version')}":
        raise ValueError(
            f"release tag {expected_tag!r} does not match candidate version {manifest.get('version')!r}"
        )

    wheel, sdist = _distribution_files(candidate_dir)
    actual_files = {wheel.name: wheel, sdist.name: sdist}
    records = manifest.get("artifacts")
    if not isinstance(records, list) or len(records) != 2:
        raise ValueError("candidate manifest must describe exactly two artifacts")
    recorded_files = {record.get("filename"): record for record in records}
    if set(recorded_files) != set(actual_files):
        raise ValueError("candidate manifest artifact inventory does not match dist directory")
    for filename, path in actual_files.items():
        record = recorded_files[filename]
        if record.get("sha256") != _sha256(path) or record.get("size") != path.stat().st_size:
            raise ValueError(f"candidate artifact integrity check failed: {filename}")

    wheel_metadata = _wheel_metadata(wheel)
    sdist_metadata = _sdist_metadata(sdist)
    identity = _identity(wheel_metadata, wheel)
    if identity != _identity(sdist_metadata, sdist):
        raise ValueError("candidate wheel and sdist identities do not match")
    if identity != (manifest.get("name"), manifest.get("version")):
        raise ValueError("candidate metadata does not match the manifest")
    public_metadata = _public_metadata(wheel_metadata)
    if public_metadata != _public_metadata(sdist_metadata):
        raise ValueError("candidate wheel and sdist public metadata do not match")
    if public_metadata != manifest.get("metadata"):
        raise ValueError("candidate public metadata does not match the manifest")


def compare_wheel(
    candidate_dir: Path,
    rebuilt_dir: Path,
    *,
    require_byte_identical: bool = False,
) -> None:
    candidate_wheel, _ = _distribution_files(candidate_dir)
    rebuilt_wheels = tuple(rebuilt_dir.glob("*.whl"))
    if len(rebuilt_wheels) != 1:
        raise ValueError(f"rebuilt directory must contain one wheel, found {len(rebuilt_wheels)}")
    rebuilt_wheel = rebuilt_wheels[0]
    if candidate_wheel.name != rebuilt_wheel.name:
        raise ValueError("rebuilt wheel filename does not match the candidate")
    with (
        zipfile.ZipFile(candidate_wheel) as candidate_archive,
        zipfile.ZipFile(rebuilt_wheel) as rebuilt_archive,
    ):
        candidate_members = {
            name: candidate_archive.read(name) for name in candidate_archive.namelist()
        }
        rebuilt_members = {name: rebuilt_archive.read(name) for name in rebuilt_archive.namelist()}
    if candidate_members != rebuilt_members:
        differing_members = sorted(
            name
            for name in candidate_members.keys() | rebuilt_members.keys()
            if candidate_members.get(name) != rebuilt_members.get(name)
        )
        raise ValueError(f"rebuilt wheel contents do not match the candidate: {differing_members}")
    if require_byte_identical and _sha256(candidate_wheel) != _sha256(rebuilt_wheel):
        raise ValueError("rebuilt wheel is not byte-identical to the candidate")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)

    build_parser = subparsers.add_parser("build")
    build_parser.add_argument("candidate_dir", type=Path)
    build_parser.add_argument("--python", default=sys.executable)
    build_parser.add_argument("--wheel", action="store_true")

    install_parser = subparsers.add_parser("install")
    install_parser.add_argument("--python", required=True)
    install_parser.add_argument("requirements", nargs=argparse.REMAINDER)

    inventory_parser = subparsers.add_parser("inventory")
    inventory_parser.add_argument("destination", type=Path)
    inventory_parser.add_argument("--python", required=True)
    inventory_parser.add_argument("--exclude-project", action="store_true")
    inventory_parser.add_argument("--include", action="append", default=[])

    audit_parser = subparsers.add_parser("validate-audit")
    audit_parser.add_argument("report", type=Path)
    audit_parser.add_argument("requirements", type=Path)
    audit_parser.add_argument("--policy", type=Path, required=True)

    create_parser = subparsers.add_parser("create")
    create_parser.add_argument("candidate_dir", type=Path)
    create_parser.add_argument("--commit-sha", required=True)
    create_parser.add_argument("--git-tree", required=True)

    verify_parser = subparsers.add_parser("verify")
    verify_parser.add_argument("candidate_dir", type=Path)
    verify_parser.add_argument("--expected-commit")
    verify_parser.add_argument("--expected-tree")
    verify_parser.add_argument("--expected-tag")

    compare_parser = subparsers.add_parser("compare-wheel")
    compare_parser.add_argument("candidate_dir", type=Path)
    compare_parser.add_argument("rebuilt_dir", type=Path)
    compare_parser.add_argument("--require-byte-identical", action="store_true")
    return parser


def main() -> None:
    args = _parser().parse_args()
    if args.command == "build":
        build(args.candidate_dir, args.python, wheel_only=args.wheel)
    elif args.command == "install":
        requirements = args.requirements
        if requirements[:1] == ["--"]:
            requirements = requirements[1:]
        if not requirements:
            raise ValueError("At least one install requirement is required")
        install_requirements(args.python, requirements)
    elif args.command == "inventory":
        freeze_requirements(
            args.destination,
            args.python,
            exclude_project=args.exclude_project,
            include=tuple(args.include),
        )
    elif args.command == "validate-audit":
        try:
            sys.exit(int(validate_audit(args.report, args.requirements, args.policy)))
        except (KeyError, ValueError, TypeError, OSError, ImportError) as error:
            print(f"Invalid dependency audit: {error}", file=sys.stderr)
            sys.exit(2)
    elif args.command == "create":
        create(args.candidate_dir, args.commit_sha, args.git_tree)
    elif args.command == "verify":
        verify(
            args.candidate_dir,
            expected_commit=args.expected_commit,
            expected_tree=args.expected_tree,
            expected_tag=args.expected_tag,
        )
    else:
        compare_wheel(
            args.candidate_dir,
            args.rebuilt_dir,
            require_byte_identical=args.require_byte_identical,
        )


if __name__ == "__main__":
    main()
