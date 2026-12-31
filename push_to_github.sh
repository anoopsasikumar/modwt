#!/usr/bin/env bash
# Put this project on GitHub.
#
# Usage (from this folder):
#   bash push_to_github.sh <github-username> "<Your Full Name>" [email]
#
#   github-username  your GitHub account name, e.g. asha-k
#   Your Full Name   as it should appear in LICENSE, CITATION.cff and pyproject.toml
#   email            optional; used for the commit. Default: GitHub's private
#                    no-reply address for your account.
#
# What it does:
#   1. Replaces the placeholders YOUR_GITHUB_USERNAME / YOUR_NAME in the files.
#   2. Creates a git repository with one commit on branch "main".
#   3. Creates github.com/<username>/modwt and pushes, using the GitHub CLI
#      ("gh") if it is installed and logged in; otherwise it tells you the two
#      steps to do by hand.
#   4. Turns on GitHub Pages for the manual (with gh).
#
# Options (environment variables):
#   REPO_NAME=name     repository name (default: modwt)
#   VISIBILITY=private create a private repository (default: public)
#   REMOTE_URL=url     push to this URL instead of github.com (for testing)
#   NO_GH=1            do not use the GitHub CLI even if installed
set -euo pipefail

if [ $# -lt 2 ]; then
  sed -n '2,24p' "$0" | sed 's/^# \{0,1\}//'
  exit 1
fi

USERNAME="$1"
FULLNAME="$2"
EMAIL="${3:-${USERNAME}@users.noreply.github.com}"
REPO="${REPO_NAME:-modwt}"
VISIBILITY="${VISIBILITY:-public}"

if ! [[ "$USERNAME" =~ ^[A-Za-z0-9]([A-Za-z0-9-]{0,37}[A-Za-z0-9])?$ ]]; then
  echo "error: '$USERNAME' does not look like a GitHub username" >&2
  exit 1
fi
command -v git >/dev/null || { echo "error: git is not installed (https://git-scm.com/downloads)" >&2; exit 1; }
cd "$(dirname "$0")"
[ -f pyproject.toml ] && [ -d src/modwt ] || { echo "error: run this from the modwt project folder" >&2; exit 1; }

# ---- 1. fill in placeholders -------------------------------------------------
GIVEN="${FULLNAME% *}"
FAMILY="${FULLNAME##* }"
[ "$GIVEN" = "$FULLNAME" ] && GIVEN=""

escape() { printf '%s' "$1" | sed -e 's/[\/&|]/\\&/g'; }
U=$(escape "$USERNAME"); N=$(escape "$FULLNAME"); G=$(escape "$GIVEN"); F=$(escape "$FAMILY"); R=$(escape "$REPO")

FILES=$(grep -rlI --exclude-dir=.git --exclude=push_to_github.sh \
        -e YOUR_GITHUB_USERNAME -e YOUR_NAME -e YOUR_GIVEN_NAMES -e YOUR_FAMILY_NAME . || true)
if [ -n "$FILES" ]; then
  if [ -z "$GIVEN" ] && [ -f CITATION.cff ]; then
    # one-word name: CITATION.cff must not have an empty given-names field
    sed -i.bak '/YOUR_GIVEN_NAMES/d' CITATION.cff && rm -f CITATION.cff.bak
  fi
  for f in $FILES; do
    sed -i.bak \
      -e "s|YOUR_GITHUB_USERNAME|$U|g" \
      -e "s|YOUR_GIVEN_NAMES|$G|g" \
      -e "s|YOUR_FAMILY_NAME|$F|g" \
      -e "s|YOUR_NAME|$N|g" "$f"
    rm -f "$f.bak"
  done
  if [ "$REPO" != "modwt" ]; then
    for f in README.md mkdocs.yml pyproject.toml CITATION.cff CONTRIBUTING.md RELEASING.md docs/*.md; do
      [ -f "$f" ] && sed -i.bak -e "s|github.com/$U/modwt|github.com/$U/$R|g" \
        -e "s|$U.github.io/modwt|$U.github.io/$R|g" -e "s|$U/modwt\$|$U/$R|g" "$f" && rm -f "$f.bak"
    done
  fi
  echo "Filled in your details in: $(echo $FILES | tr '\n' ' ')"
else
  echo "Placeholders already filled in; leaving files as they are."
fi

# ---- 2. git repository -------------------------------------------------------
if [ ! -d .git ]; then
  git init -q
  git checkout -q -b main 2>/dev/null || git symbolic-ref HEAD refs/heads/main
fi
git config user.name >/dev/null || git config user.name "$FULLNAME"
git config user.email >/dev/null || git config user.email "$EMAIL"
git add -A
if git diff --cached --quiet; then
  echo "Nothing new to commit."
else
  if git rev-parse -q --verify HEAD >/dev/null; then
    git commit -q -m "Update project files"
  else
    git commit -q -m "modwt 0.3.0: MODWT for Python with statistics, forecasting tools, plots and a PyTorch backend"
  fi
  echo "Committed $(git ls-files | wc -l | tr -d ' ') files on branch $(git branch --show-current)."
fi

# ---- 3. create the GitHub repository and push --------------------------------
if [ -n "${REMOTE_URL:-}" ]; then
  git remote remove origin 2>/dev/null || true
  git remote add origin "$REMOTE_URL"
  git push -q -u origin main
  echo "Pushed to $REMOTE_URL"
  exit 0
fi

if [ -z "${NO_GH:-}" ] && command -v gh >/dev/null && gh auth status >/dev/null 2>&1; then
  if gh repo view "$USERNAME/$REPO" >/dev/null 2>&1; then
    echo "github.com/$USERNAME/$REPO already exists; pushing to it."
    git remote get-url origin >/dev/null 2>&1 || git remote add origin "https://github.com/$USERNAME/$REPO.git"
    git push -u origin main
  else
    gh repo create "$USERNAME/$REPO" "--$VISIBILITY" --source . --remote origin --push \
      --description "Maximal overlap discrete wavelet transform (MODWT) for Python: statistics, leak-free forecasting, plots, PyTorch/GPU"
  fi
  # ---- 4. GitHub Pages for the manual ----
  if gh api -X POST "repos/$USERNAME/$REPO/pages" -f build_type=workflow >/dev/null 2>&1 \
     || gh api -X PUT "repos/$USERNAME/$REPO/pages" -f build_type=workflow >/dev/null 2>&1; then
    echo "GitHub Pages turned on; the manual will appear at https://$USERNAME.github.io/$REPO/ in a few minutes."
  else
    echo "Could not turn on GitHub Pages automatically. Do it by hand: Settings > Pages > Source: GitHub Actions."
  fi
  echo
  echo "Done: https://github.com/$USERNAME/$REPO"
else
  git remote get-url origin >/dev/null 2>&1 || git remote add origin "https://github.com/$USERNAME/$REPO.git"
  cat <<MSG

Your files are committed. Two steps left (the GitHub CLI "gh" is not set up):

  1. Create an EMPTY repository at https://github.com/new
       Repository name: $REPO     (no README, no .gitignore, no license)

  2. Push:
       git push -u origin main

     When asked for a password, paste a personal access token
     (https://github.com/settings/tokens, "repo" scope), not your password.

  Then turn on the manual site: Settings > Pages > Source: GitHub Actions.
MSG
fi
