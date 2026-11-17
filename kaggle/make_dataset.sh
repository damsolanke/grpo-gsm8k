#!/usr/bin/env bash
# Builds kaggle/dist/ for `kaggle datasets create -p kaggle/dist` (or `datasets version`): a tarball of
# the committed tree plus the dataset metadata. It uses `git archive HEAD`, so edits that are not
# committed never ship, and the archive records the commit in .git_archival.txt.
set -euo pipefail

repo="$(git -C "$(dirname "$0")/.." rev-parse --show-toplevel)"
cd "$repo"

if [ -n "$(git status --porcelain --untracked-files=no)" ]; then
  echo "tracked files have uncommitted changes; commit first so the tarball matches a commit" >&2
  exit 1
fi

dist="$repo/kaggle/dist"
rm -rf "$dist"
mkdir -p "$dist"
git archive --format=tar.gz --prefix=grpo-gsm8k/ -o "$dist/grpo-gsm8k-code.tar.gz" HEAD
cp "$repo/kaggle/dataset-metadata.json" "$dist/"

echo "commit $(git rev-parse HEAD)"
shasum -a 256 "$dist/grpo-gsm8k-code.tar.gz"
ls -l "$dist"
