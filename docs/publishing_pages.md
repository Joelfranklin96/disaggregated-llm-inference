# Publish the portfolio with GitHub Pages

The site source is in `site/`. `scripts/build_pages.py` packages the HTML, CSS, JS and
icon with three plots copied unchanged from `results/`. It does not publish logs,
datasets or credential files. The site has no package installation step, analytics
service, or GPU requirement.

## Preview locally

From the repository root with Python 3.10+ and no extra dependencies:

```bash
python scripts/build_pages.py --out build/preview/disaggregated-llm-inference
python -m http.server 8000 --bind 127.0.0.1 --directory build/preview
```

Open [the local preview](http://127.0.0.1:8000/disaggregated-llm-inference/). Using a
subdirectory here matches the URL structure of a GitHub Pages project site. The preview
output is git-ignored; stop the server with Ctrl+C when finished.

## Deploy on GitHub

1. In the GitHub repository, open **Settings → Pages**. Under **Build and deployment**,
   set **Source** to **GitHub Actions**. You do not need to select a branch or create
   a `gh-pages` branch.
2. Commit `site/`, `scripts/build_pages.py`, `.github/workflows/pages.yml`,
   `docs/publishing_pages.md` and the README update, then push to `main`.
3. Open **Actions → Deploy portfolio to GitHub Pages**. The push should start the workflow.
   If it did not, or Pages was enabled afterward, use **Run workflow**, select `main`,
   and run it manually. The workflow build uses the same script as the local preview.
4. Open the **github-pages** deployment link from the successful run. The expected
   address is `https://joelfranklin96.github.io/disaggregated-llm-inference/`. Use the URL
   reported by GitHub as the source of truth.

Subsequent pushes to `main` that change the site source, its build or workflow, or one
of its three plot files trigger a rebuild. The site links out to the Markdown report
and data on GitHub, so doc-only changes do not need a deployment.

## Add the URL to the repository's About section

On the repository home page, click the gear icon next to **About** in the right-hand
sidebar. Paste the deployed address into **Website**, or choose **Use your GitHub Pages
website** if offered, then save. Confirm the new About link opens the site.
