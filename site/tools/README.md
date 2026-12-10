# Site tools

The site is plain files. Edit the HTML directly, then check it. Nothing in this folder is published.

| Command | What it does |
|---|---|
| `python3 site/tools/check_site.py` | Links, menu, names, code excerpts, numbers, timeline dates, required sections. `--self-test` proves each rule works. |
| `node site/tools/check_browser.mjs` | Opens every page in Chrome, from disk and from a server, and uses the demo and the figures. First: `npm install` in this folder. |
| `node site/tools/check_demo.mjs` | Every demo program on the browser emulator against the native one. |
| `node site/tools/check_window.mjs`, `check_workforce.mjs` | The two interactive figures against the emulator. |
| `python3 site/tools/check_commands.py CLONE` | Runs every command shown on the site in a clone of the repo (about 10 minutes). |
| `python3 site/tools/build_demo.py` | Rebuilds `site/demo/`. Only needed when the emulator or a demo program changes. Needs Emscripten in `~/emsdk`. |
| `site/tools/publish.sh [--push]` | Assembles the site; with `--push`, publishes it on `gh-pages`. |

- **Code excerpts** (`<pre data-src data-lines>`) and source links are pinned to the commit `REF` in `check_site.py`.
- **Numbers** (`<span data-fact="id">`) are listed in `facts.json` with the file that proves them. Measurements made for the site are in `measured/`.
- `names.txt` (not in git) can hold extra names that must not appear on the site.
