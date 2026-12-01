#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
remote=https://github.com/sammccallum/reversible-solvers.git
revision=344f914399ed4cd4d823d18e0a12d67ba5a75c88
target=upstream/reversible-solvers

mkdir -p upstream
# Keep the build-time checkout and its local ignore file out of the enclosing repository.
if [[ ! -e upstream/.gitignore ]]; then
    printf '*\n' > upstream/.gitignore
fi

if [[ -e "$target" ]]; then
    if [[ -e "$target/.git" ]] &&
        [[ "$(git -C "$target" rev-parse HEAD)" == "$revision" ]] &&
        [[ -z "$(git -C "$target" status --porcelain --untracked-files=all)" ]]; then
        printf 'Using pinned upstream %s\n' "$revision"
        exit 0
    fi
    printf 'Expected a clean checkout at %s (%s)\n' "$target" "$revision" >&2
    exit 1
fi

scratch="$(mktemp -d "$PWD/upstream/.fetch.XXXXXX")"
trap 'rm -rf -- "$scratch"' EXIT
git -C "$scratch" init --quiet
git -C "$scratch" -c core.autocrlf=false fetch --quiet --depth 1 "$remote" "$revision"
git -C "$scratch" -c core.autocrlf=false checkout --quiet --detach FETCH_HEAD
[[ "$(git -C "$scratch" rev-parse HEAD)" == "$revision" ]]
mv -T -- "$scratch" "$target"
printf 'Fetched pinned upstream %s\n' "$revision"
