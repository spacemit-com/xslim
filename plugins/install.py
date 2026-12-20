"""Install the shared XSlim skill into explicit project directories."""

import argparse
from pathlib import Path

HOST_DIRS = {"dsh": ".dsh", "codex": ".agents", "claude": ".claude"}
BUNDLE = Path("skills/xslim-tune/SKILL.md")


def install(project, host):
    root = project.resolve(strict=True)
    if not root.is_dir():
        raise ValueError("Expected an existing project directory")
    content = (Path(__file__).resolve().parent / "xslim" / BUNDLE).read_bytes()
    destinations = []
    for name, directory in HOST_DIRS.items():
        if host not in ("all", name):
            continue
        target = root / directory / BUNDLE
        if target.resolve() != target or target.is_symlink():
            raise ValueError(f"Refusing a redirected target: {target}")
        if target.exists():
            if not target.is_file() or target.read_bytes() != content:
                raise FileExistsError(f"Resolve local changes before installing: {target}")
        else:
            destinations.append(target)
    for target in destinations:
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as stream:
            stream.write(content)
        print(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", required=True, choices=(*HOST_DIRS, "all"))
    parser.add_argument("--project", required=True, type=Path)
    args = parser.parse_args()
    try:
        install(args.project, args.host)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
