# Building the RL4Grid manual

Edit the public Markdown in `docs/`. Navigation and the list of public pages
live in `web/build.py`. The build converts equations to native MathML,
highlights code, creates a local search index and checks internal links.
No private dataset, GitHub token or solver is needed.

Run from the repository root with a fresh Python 3.10+ environment.

```sh
python -m pip install -r web/requirements.txt
python web/build.py
python -m pip install .
python web/check.py
python -m http.server 8000 --bind 127.0.0.1 --directory site
```

Open [the local preview](http://127.0.0.1:8000/) or double-click
`site/index.html` for offline use. The Python checks execute the seven
self-contained snippets from the rendered pages. The example for opening
a portable dataset requires user-provided inputs and runs separately.

To host the manual, serve only the generated `site/` directory. The relative
links work at the root of a domain or in a project subdirectory. Keep
`.nojekyll` when using GitHub Pages with a publishing branch. The site
has no remote script, font or search dependencies.
