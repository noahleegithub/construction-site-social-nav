#!/usr/bin/env python
"""Build a single self-contained file for the Robotarium hardware portal.

    python scripts/build_robotarium_submission.py
    python scripts/build_robotarium_submission.py --check

The portal accepts individual files only (no zip, no directory uploads) and
requires one uploaded file to be selected as the main file. This script inlines
the transitive ``construction_nav`` imports of the hardware entry point into a
single ``robotarium_submission.py`` with the same module names, so the uploaded
file can be the main file by itself.
"""

from __future__ import annotations

import argparse
import ast
import graphlib
import hashlib
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ENTRY = "construction_nav.robotarium.submission"
ARTIFACT_NAME = "robotarium_submission.py"

# Imports inside functions are lazy and are not part of the module import
# graph. The fixed-radius planner's constant-velocity fallback is one such
# import, so include that package explicitly. The learned predictors are
# deliberately not pulled in: they need PyTorch and are not part of this
# baseline.
EXTRA_MODULES = (
    "construction_nav.predict",
    "construction_nav.numpy_infer",
)


def _module_file(name: str) -> tuple[Path, bool] | None:
    """Return ``(path, is_package)`` for a local module, or ``None``."""
    base = ROOT.joinpath(*name.split("."))
    if base.is_dir() and (base / "__init__.py").is_file():
        return base / "__init__.py", True
    path = base.with_suffix(".py")
    if path.is_file():
        return path, False
    return None


class _TopLevelImports(ast.NodeVisitor):
    """Collect module-level imports, ignoring imports inside functions."""

    def __init__(self) -> None:
        self.names: set[str] = set()

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        return

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        return

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        return

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            if alias.name == "construction_nav" or alias.name.startswith(
                "construction_nav."
            ):
                self.names.add(alias.name)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if node.level or not node.module:
            return
        if not (
            node.module == "construction_nav"
            or node.module.startswith("construction_nav.")
        ):
            return
        candidates = [
            f"{node.module}.{alias.name}"
            for alias in node.names
            if _module_file(f"{node.module}.{alias.name}") is not None
        ]
        if candidates:
            self.names.update(candidates)
        else:
            self.names.add(node.module)


def _local_imports(path: Path) -> set[str]:
    """Find the module-level ``construction_nav`` imports in one module."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    visitor = _TopLevelImports()
    visitor.visit(tree)
    return visitor.names


def discover_modules() -> dict[str, dict]:
    """Collect the transitive local imports of the hardware entry point."""
    modules: dict[str, dict] = {}
    queue = [ENTRY, *EXTRA_MODULES]
    while queue:
        name = queue.pop()
        if name in modules:
            continue
        found = _module_file(name)
        if found is None:
            if name == ENTRY:
                raise RuntimeError(f"entry point not found: {name}")
            continue
        path, is_package = found
        deps = _local_imports(path)
        modules[name] = {
            "path": path,
            "is_package": is_package,
            "source": path.read_text(encoding="utf-8"),
            "deps": deps,
        }
        queue.extend(
            dep for dep in sorted(deps) if _module_file(dep) is not None
        )
        # Package __init__ modules are part of the import path even when a
        # module imports only a submodule.
        parts = name.split(".")
        for i in range(1, len(parts)):
            prefix = ".".join(parts[:i])
            if prefix not in modules and _module_file(prefix) is not None:
                queue.append(prefix)
    return modules


def module_order(modules: dict[str, dict]) -> list[str]:
    """Topologically order modules so dependencies execute first."""
    deps = {
        name: sorted(dep for dep in info["deps"] if dep in modules)
        for name, info in modules.items()
    }
    return list(graphlib.TopologicalSorter(deps).static_order())


def render(modules: dict[str, dict], order: list[str], planner: str, weights_b64: str) -> str:
    """Render the single-file bundle."""
    lines = [
        '"""Auto-generated Robotarium hardware submission.',
        "",
        "Upload this file to the Robotarium portal and select it as the main",
        "file. It embeds the construction_nav modules used by the experiment;",
        "it does not import the repository package at runtime.",
        '"""',
        "",
        "from __future__ import annotations",
        "",
        "import sys",
        "import types",
        "",
        "_MODULES = {",
    ]
    for name in order:
        info = modules[name]
        lines.append(f"    {name!r}: ({info['is_package']!r}, {info['source']!r}),")
    lines.extend(
        [
            "}",
            "",
            "_ORDER = [",
            *[f"    {name!r}," for name in order],
            "]",
            "",
            "# Register every module before executing any of them so package-style",
            "# imports resolve even when a package __init__ is executed later.",
            "for _name in _MODULES:",
            "    _module = types.ModuleType(_name)",
            "    _module.__package__ = _name.rpartition('.')[0]",
            "    if _MODULES[_name][0]:",
            "        _module.__path__ = []",
            "    sys.modules[_name] = _module",
            "",
            "for _name in _ORDER:",
            "    _source = _MODULES[_name][1]",
            "    exec(",
            "        compile(_source, f'<bundle:{_name}>', 'exec'),",
            "        sys.modules[_name].__dict__,",
            "    )",
            "",
            "from construction_nav.robotarium.submission import main",
            "",
            f"_SUBMISSION = sys.modules['construction_nav.robotarium.submission']",
            f"_SUBMISSION.PLANNER = {planner!r}",
            f"_SUBMISSION.WEIGHTS_B64 = {weights_b64!r}",
            "",
            "if __name__ == '__main__':",
            "    raise SystemExit(main())",
            "",
        ]
    )
    return "\n".join(lines)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build(out_dir: Path, planner: str = "fixed-radius") -> Path:
    """Write the single-file artifact for ``planner`` and return its path."""
    out_dir.mkdir(parents=True, exist_ok=True)

    # Remove the zip/staging artifacts produced by earlier versions so they
    # cannot be uploaded by mistake.
    legacy_zip = out_dir / "robotarium_submission.zip"
    if legacy_zip.exists():
        legacy_zip.unlink()
    legacy_dir = out_dir / "robotarium_submission"
    if legacy_dir.exists():
        shutil.rmtree(legacy_dir)

    weights_b64 = ""
    if planner in {"diffusion", "trajectron"}:
        from construction_nav.numpy_infer import blob_from_checkpoint

        weights_b64 = blob_from_checkpoint(str(ROOT / "checkpoints" / f"{planner}.pt"))

    modules = discover_modules()
    order = module_order(modules)
    source = render(modules, order, planner, weights_b64)
    name = ARTIFACT_NAME if planner == "fixed-radius" else f"robotarium_{planner}.py"
    compile(source, str(out_dir / name), "exec")

    artifact = out_dir / name
    artifact.write_text(source, encoding="utf-8")
    return artifact


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--planner",
        default="fixed-radius",
        choices=["fixed-radius", "orca", "oracle", "diffusion", "trajectron"],
        help="planner to embed (default: fixed-radius)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "dist",
        help="directory for the single generated file (default: dist/)",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="run the generated file locally from a clean temporary directory",
    )
    args = parser.parse_args()

    artifact = build(args.out_dir, args.planner)
    print(f"artifact: {artifact}")
    print(f"size: {artifact.stat().st_size} bytes")
    print(f"sha256: {_sha256(artifact)}")

    if args.check:
        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run(
                [sys.executable, str(artifact)],
                cwd=tmp,
                check=True,
                timeout=300,
            )
        print("local check passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
