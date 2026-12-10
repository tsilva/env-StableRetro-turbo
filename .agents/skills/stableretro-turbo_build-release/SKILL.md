---
name: stableretro-turbo_build-release
description: Launch and monitor the env-stableretro-turbo release flow. Use when the user says /stableretro-turbo_build-release, asks to build/publish/cut the next release, asks for a specific post-version release, or wants the PyPI link after publishing.
---

# Build Release

Read and apply the shared `$private-skills_release-workflow` skill at
`/Users/tsilva/.agents/skills/private-skills/private-skills_release-workflow/SKILL.md` before execution.
It owns common preflight, publication safeguards, `$private-skills_push` integration,
workflow monitoring, verification, and reporting. The rules below are this
project's adapter; they retain its invocation default and required gates.
If the shared skill is unavailable, stop and report the missing dependency.

A bare `$stableretro-turbo_build-release` or `/stableretro-turbo_build-release` invocation requests the full
publication flow. Explicitly local, dry-run, or inspection requests must not
launch `make release`, which commits, tags, and pushes.

Use this skill to cut an `env-stableretro-turbo` release by delegating to the
repo-owned release target. Do not recreate the old hand-written build workflow
unless `make release` itself is blocked and the user explicitly asks for manual
recovery.

`make release` owns the release mechanics:

- creates/updates `.venv314`;
- verifies the tree is clean and the branch is synced with its upstream;
- checks the upstream Stable Retro base version;
- checks the target version is unused on PyPI;
- bumps `env_stableretro_turbo/VERSION.txt`;
- commits the version bump as `Release v<version>`;
- tags `v<version>`;
- atomically pushes the branch and tag;
- lets GitHub Actions build, validate, and publish the wheels through trusted
  publishing.

The release targets are exactly `macos-arm64` and `linux-x86_64`, plus a source
distribution.

## Required certification

Before launching a publishing command, confirm the following existing
specification requirements in the repository-owned release path.

The root specification also requires the exact final canonical-host wheel to
pass immutable TurboBench parity profiles for canonical Mario and Breakout;
checkout or quick results do not satisfy that release gate. Confirm the
repository-owned path provides that evidence before publication.

## Flow

1. Do a small orientation check, but do not duplicate the release script:

```bash
git status --short --branch
sed -n '1,80p' GNUmakefile
sed -n '1,180p' scripts/release.py
```

If the tree is dirty, stop before launching and report the dirty files. Do not
commit, clean, pull, push, or switch branches unless the user asks.

2. Launch the release from the repo root:

```bash
make release
```

For an explicit target version:

```bash
RELEASE_ARGS="--to 1.0.1.postN" make release
```

Use the exact command name `make release`. If a user mistypes it as
`make releaes`, treat that as a typo unless the repo actually has a `releaes`
target.

3. Monitor the `make release` process.

If it fails before pushing, report the failing gate or command and stop. Typical
failures are a dirty tree, unsynced branch, existing tag, upstream base mismatch,
or an existing PyPI version. Release notes follow the shared workflow policy
and are generated from commits by the shared helper in the GitHub Release job.

If it succeeds, capture the printed tag from output such as:

```text
Released v1.0.1.postN: pushed <branch> and tag to <remote>.
GitHub Actions will build, validate, and publish the release wheels from the pushed tag.
```

4. Follow shared monitoring for the `Release` workflow in `release.yml` at
the full `v<version>` tag SHA. Verify the exact `env-stableretro-turbo` PyPI
version contains only the supported macOS arm64 and Linux x86_64 wheels plus
one source distribution. Allow up to 90 attempts at 20-second intervals for
PyPI visibility, with a 20-second request timeout.

## Update GradLab after successful publication

After the release succeeds and the exact PyPI version and required GitHub
Release artifacts pass external verification, update GradLab to consume the
latest successfully published `env-stableretro-turbo` version. Complete
this step as part of the full publication flow; local builds, dry runs, and
inspection-only requests do not trigger it.

Read `/Users/tsilva/repos/tsilva/gradlab/AGENTS.md` and its required
specifications before editing. Synchronize GradLab's current branch with its
configured upstream and preserve existing work. Update every matching exact
pin in `pyproject.toml`, including platform-specific project dependencies and
the `train-runtime` dependency group. Use the just-verified release version;
if GradLab already consumes a newer verified publication, do not downgrade it.
Once the new release is at least 24 hours old (GradLab's release-age window
has no per-package exceptions), regenerate `uv.lock` with
`uv lock --upgrade-package env-stableretro-turbo`,
preserving unrelated pins and supply-chain constraints. Review the dependency diff, validate lock consistency,
and run GradLab's relevant provider compatibility checks.

Report the GradLab version/pin and lockfile update separately from release
success. If synchronization, resolution, or validation fails, preserve the
published release and report the downstream update as incomplete with its
blocker; do not repeat publication.
