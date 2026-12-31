# Releasing to PyPI

Releases are published automatically by `.github/workflows/release.yml` when
you publish a GitHub release. It uses PyPI trusted publishing, so no password
or token is stored in GitHub.

## One-time setup

1. Create an account at https://pypi.org (and turn on two-factor login).
2. Go to https://pypi.org/manage/account/publishing/ and add a
   **pending publisher**:
   - PyPI project name: `modwt`
   - Owner: `anoopsasikumar`
   - Repository name: `modwt`
   - Workflow name: `release.yml`
   - Environment name: `pypi`
3. In the GitHub repository, open **Settings → Environments → New
   environment** and create one named `pypi`.

## Each release

1. Update the version in `pyproject.toml` and `src/modwt/__init__.py`, and add
   an entry to `CHANGELOG.md`.
2. Commit and push to `main`; wait for the tests to pass.
3. On GitHub: **Releases → Draft a new release**, create a tag such as
   `v0.3.0`, add notes (copy from the changelog) and click **Publish
   release**.
4. Watch the **Actions** tab: the `release` workflow builds the package and
   uploads it. After a minute, `pip install modwt` installs the new version.

If the name `modwt` is taken by the time you register, choose another name
and change `name` in `pyproject.toml`, the publisher settings and the
`url` in `release.yml`.
