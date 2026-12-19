<p align="center">
  <img src="./logo.png" alt="StableRetro-turbo" width="260" />
  <br />
  <!-- repo-tagline:start -->
  <strong>🚀 Blazing-fast Stable Retro fork with native vectorization and preprocessing 🚀</strong>
  <!-- repo-tagline:end -->
</p>

<p align="center">
  <a href="https://github.com/tsilva/env-StableRetro-turbo/actions/workflows/test-python.yml?query=branch%3Aturbo"><img src="https://img.shields.io/github/actions/workflow/status/tsilva/env-StableRetro-turbo/test-python.yml?branch=turbo&amp;label=CI" alt="Python tests status on turbo" /></a>
  <a href="https://pypi.org/project/env-stableretro-turbo/"><img src="https://img.shields.io/pypi/v/env-stableretro-turbo?label=PyPI" alt="Latest env-stableretro-turbo version on PyPI" /></a>
  <a href="https://github.com/tsilva/env-StableRetro-turbo/blob/turbo/pyproject.toml"><img src="https://img.shields.io/badge/Python-3.14-blue" alt="Python 3.14" /></a>
</p>

Stable Retro Turbo provides Gymnasium-compatible retro game environments with
native vector execution and preprocessing. Use the `env_stableretro_turbo`
import and supply your own legally obtained ROMs.

## Quickstart

Release wheels require Python 3.14 on Apple silicon macOS or x86-64 Linux.

```bash
uv venv --python 3.14
source .venv/bin/activate
uv pip install env-stableretro-turbo
python -m env_stableretro_turbo.import /path/to/your/roms
env-stableretro-turbo play --list
```

The last command lists imported games. Run `env-stableretro-turbo play GAME_ID`
to open one. The [Turbo Vector API v2](docs/env-stableretro-turbo-guide.md#turbo-vector-api-v2)
explains vector observations, lane resets, and compatibility.

[Read the stable retro turbo user guide](docs/env-stableretro-turbo-guide.md) for the full reference.

## License

[MIT](LICENSE)
