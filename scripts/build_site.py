"""Assemble the static site for GitHub Pages.

The customer demo becomes the site root and the advisor area sits under /advisor/:

    web/demo/      ->  <out>/
    web/advisor/   ->  <out>/advisor/

The pages link to each other with paths relative to the repo layout, so those few links are
rewritten for the site layout. Each rewrite must match exactly once, otherwise the build fails
instead of publishing a site with a broken link.

Usage: python scripts/build_site.py [out_dir]   (default: _site)
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WEB = ROOT / "web"

# file in the built site -> [(text in the repo layout, text in the site layout)]
REWRITES = {
    "index.html": [
        ('href="../advisor/index.html"', 'href="advisor/"'),
    ],
    "advisor/index.html": [
        ('site:"../demo/index.html"', 'site:"../"'),
        ('ASSET="../demo/assets/"', 'ASSET="../assets/"'),
    ],
    "advisor/analysis.html": [
        ('site:"../demo/index.html"', 'site:"../"'),
    ],
}


def build(out: Path) -> None:
    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(WEB / "demo", out)
    shutil.copytree(WEB / "advisor", out / "advisor")

    for name, pairs in REWRITES.items():
        path = out / name
        text = path.read_text(encoding="utf-8")
        for old, new in pairs:
            found = text.count(old)
            if found != 1:
                raise SystemExit(f"{name}: expected one {old!r}, found {found}")
            text = text.replace(old, new)
        path.write_text(text, encoding="utf-8")

    leftovers = [
        str(p.relative_to(out))
        for p in sorted(out.rglob("*.html"))
        if "../demo/" in p.read_text(encoding="utf-8")
    ]
    if leftovers:
        raise SystemExit(f"links to ../demo/ left in: {', '.join(leftovers)}")

    (out / ".nojekyll").touch()
    pages = sum(1 for _ in out.rglob("*.html"))
    files = sum(1 for p in out.rglob("*") if p.is_file())
    print(f"built {out} ({pages} pages, {files} files)")


if __name__ == "__main__":
    build(Path(sys.argv[1] if len(sys.argv) > 1 else "_site").resolve())
