# Project Notes

## Product Specifications

When specifications exist, use `$private-skills_specs-author` for substantive work and
specification changes. Follow its shared read/reuse cadence, provisional-scenario
guidance, proportional detail, decision-based approval, and closing intent check.
The maintained procedure is `/Users/tsilva/.agents/skills/private-skills_specs-author/SKILL.md`.

## Mario State Generation

Use the repo-local `stableretro-turbo_generate-mario-states` skill when creating, validating, or deploying `SuperMarioBros-Nes-v0` `Level*.state` files.

Key guardrails:

- Do not overwrite existing Mario state files unless explicitly requested.
- Validate generated screenshots against NESMaps before treating a state as correct.
- When checking a consumer repo's installed package, run Python from that consumer repo's cwd so this checkout does not shadow the installed wheel.

## Shared release procedure

The project `stableretro-turbo_build-release` skill composes `$private-skills_release-workflow` from
`/Users/tsilva/.agents/skills/private-skills_release-workflow/SKILL.md`.
Read both for release work; keep project commands, version policy, artifact
requirements, and approval gates in the project adapter.
