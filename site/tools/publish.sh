#!/usr/bin/env bash
# Puts the finished site (site/ without tools/) on the gh-pages branch, which
# GitHub Pages serves.
#
#   site/tools/publish.sh          assembles the files in a temp folder and prints its path
#   site/tools/publish.sh --push   also commits them to gh-pages and pushes that branch
#
# The commit is made from the temp folder with its own index, so the files,
# branch and staging area you are working with are not touched.
set -euo pipefail

repo="$(cd "$(dirname "$0")/../.." && pwd)"
out="$(mktemp -d)/site"
mkdir "$out"
cp -r "$repo/site/." "$out/"
rm -rf "$out/tools" "$out/.gitignore"
touch "$out/.nojekyll"          # serve the files as they are
echo "$out ($(du -sh "$out" | cut -f1), $(find "$out" -type f | wc -l) files)"

[ "${1:-}" = "--push" ] || exit 0

cd "$repo"
export GIT_INDEX_FILE="$out/../index"
git --work-tree="$out" add --all --force .
tree="$(git write-tree)"
parent="$(git ls-remote origin refs/heads/gh-pages | cut -f1)"
if [ -n "$parent" ]; then
    git fetch --quiet origin gh-pages
    if [ "$(git rev-parse "$parent^{tree}")" = "$tree" ]; then echo "gh-pages is already up to date"; exit 0; fi
fi
commit="$(git commit-tree "$tree" ${parent:+-p "$parent"} \
    -m "Publish the RSVP site" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>")"
git push origin "$commit:refs/heads/gh-pages"
