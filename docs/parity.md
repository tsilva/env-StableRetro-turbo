# Cross-provider parity

Original `stable-retro==1.0.1` is the semantic authority for the Turbo fork.
The fork must match that authority directly; comparing only against another
Turbo environment can reproduce the same bug on both sides.

TurboBench's immutable profiles exercise two reference integrations:

- `supermario/world1-v1` assigns World 1 levels 1-1 through 1-4 across
  lanes and runs shapes 1 and 4 for 4,096 seeded transitions.
- `breakout/start-v1` uses the cartridge `Start` state and runs shapes 1 and 4
  for 4,096 seeded transitions.

TurboBench compares the native scalar authority with `RetroVecEnv` across
processed observations, lossless raw frames, actions, rewards, termination and
truncation, selected info, lane resets, RAM, and snapshot continuation. Mario
uses the canonical 2 KiB NES CPU RAM address space. The only allowed Mario
frame representation conversion removes the copied low bits from Stable
Retro's RGB888 expansion to recover the exact RGB565 native pixel code.
Breakout public RGB bytes are compared directly.

With lawful local ROMs imported, run:

```bash
turbobench parity supermario/world1-v1 \
  --candidate env-stableretro-turbo@checkout:"$PWD" \
  --allow-dirty --quick

turbobench parity breakout/start-v1 \
  --candidate env-stableretro-turbo@checkout:"$PWD" \
  --allow-dirty --quick
```

For release certification, run both profiles against the exact final wheel and
verify the receipts:

```bash
turbobench verify-parity /external/evidence/mario-env-stableretro-turbo \
  --require-canonical --require-provider env-stableretro-turbo
turbobench verify-parity /external/evidence/breakout-env-stableretro-turbo \
  --require-canonical --require-provider env-stableretro-turbo
```

The canonical gate rejects shortened workloads, missing shapes, every checkout
candidate, dirty overrides, an authority override, the wrong Stable Retro
version, failed exact checks, and receipts for a different candidate.
`--allow-dirty`, `--steps`, or `--shapes` remain useful for diagnosis but cannot
produce release evidence.

## Private CI inputs

The pinned reader uses GitHub OIDC to retrieve only the R2 pair from the
root of Infisical project `stableretro-parity` in Production. Both private
parity workflows use this signer. The Breakout oracle receives one encrypted
GET authorization for its fixed object. StableRetro receives authorizations
for its two registered objects. After a key rotation, run the download-only
check in both repositories before retiring the previous grant. Keep the public
`R2_ACCOUNT_ID` and `R2_BUCKET` variables in the GitHub `parity`
environment. No GitHub secret is required for R2. The macOS job attests
an ephemeral public key before running any repository code. The reader
encrypts only the fixed 90-second download authorizations. The receiver
consumes the envelope once and verifies sizes and digests before staging
inputs. The workflow removes both temporary files and the ciphertext artifact.

Dispatch **Verify private input delivery** on the current default branch
to check downloads and cleanup without publishing a release. Coordinate
changes to the input manifest and caller workflow with the shared registry.

The current account-owned token is `github-parity-roms-reader-20261015`, with
Object Read only access to `roms-private`, expiring **October 15, 2027**. Rotate
it before expiry: check for active consumers, create a replacement with the same
scope, update both Infisical values through protected input, and verify
the exact new identifier plus both downloads and manifest checks in that
environment before revoking the old grant. Keep downloaded ROMs temporary and
out of logs/artifacts. A download-only verification checks credential delivery
and input integrity; it does not certify wheel parity or publish a release.
