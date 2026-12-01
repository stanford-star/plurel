# Compatibility

What PluRel v2 promises about its API and its draws, and what has been checked. API changes and
migrations are listed in [CHANGELOG.md](CHANGELOG.md).

## Public surface

The public API is what `plurel.__all__` exports, with the methods and attributes of those objects
that the [README](README.md) documents:

- declarations: `Table`, `Schema`, `Numeric`, `Categorical`, `Timestamp`, `Hidden`, `Derived`,
  `Real`, `PrimaryKey`, `ForeignKey`, `Counts`, `Recorded`, `Summary`, `ByLevel`, `Scaled`, `Shares`,
  `Noise`, `Range` and the named strengths `WEAK`, `STRONG`, `LOW`, `MEDIUM`, `HIGH`;
- distributions and links: `Normal`, `Uniform`, `LogNormal`, `Exponential`, `Gamma` and the others
  exported, `RandomLink`, `HSBMLink`, `AffinityLink`, `TreeLink`, and the `Distribution`, `Link` and `NodeLink` protocols as
  extension points;
- random schemas: `SchemaPrior`, `TablePrior` and the `Choices` ranges;
- databases: `create_database`, `write_database`, `read_database`, `split_timestamps`;
- inspection: `describe()` and `explain()` on tables and schemas.

Everything else is internal and may change without notice: the modules `plurel.graph`,
`plurel.columns`, `plurel.draw`, `plurel.fit` and `plurel.links` beyond the link classes, the
compiled `Node` and `Column` (accepted by `Table` as a lower-level escape hatch, not a stable
format), and the layout of `describe()` beyond being plain JSON-ready data.

## The lifecycle

1. Declare a `Table` or `Schema`. Ranges make it a family.
2. `realize(mechanism_seed)` makes a generator: every range drawn, level cuts and scores fit to a
   calibration draw. Declarations with neither parameter ranges nor categorical scores sample
   directly.
3. `sample(rows, seed=data_seed)` returns frames. Sampling never changes the generator.

## What a draw repeats

| Promise | Holds when | Checked by |
|---|---|---|
| **Exact**: byte-identical frames | the same PluRel commit, dependency versions and platform (operating system and processor); the same declarations, table names and keys; the same mechanism seed, data seed and row counts | `test/test_fingerprints.py` against sha256 digests stored per platform: `darwin-arm64` on every CI run, Linux at each release |
| **Exact**: a generator rebuilt from its seed | as above, without the data seed | the same test: a realized generator equals one realized again, and its draws repeat |
| **Distributional**: the same mechanism, statistically | across platforms or dependency versions: the random streams are the same, but floating-point results of functions such as `exp`, `log` and matrix products may differ, and reach values that no marginal re-ranks | measured, not promised: the matrix below says which workloads still matched exactly |
| **Not promised**: the same draws across PluRel commits | a commit may change how draws are made; it says so in its PR and updates the `darwin-arm64` fingerprints | `pixi run fingerprints` rewrites this platform's; the Linux ones are rewritten at the next release (see below) |

A table's draws follow its name, else its key in the schema, and every column, key and node draws
from its own named stream, so adding a column moves no other column's draw. Row counts are part of
a draw: rows are not stable across draw sizes, and shards are independent draws under their own
seeds (see [the README](README.md#build-a-table)). The API itself is compatible within v2 except
for the breaking changes the changelog lists, each with its migration.

## Measured across platforms

The same pixi lock on macOS (osx-arm64) and Linux (linux-64) drew the same bytes for one of the
seven fingerprinted workloads, the school schema, whose numbers pass through marginals and linear
causes; the other six, which use log-normal marginals, `exp`/`log` transforms or the prior's
matrix and tree edges, differed. So exact repeatability is a within-platform promise, and the
digests are stored per platform.

How far they differ was measured at commit `e7c4421`: every fingerprinted draw saved on the Apple
M4 and on a GitHub `ubuntu-latest` runner with an AMD EPYC 7763, with `test/fingerprints.py --save`, then set side by
side with `scripts/compare_draws.py`:

| Draws | Cells that differ | Largest difference | Blank on one side, categoricals changed, cells reranked | Marginal and correlation shift |
|---|---:|---:|---:|---:|
| the four prior databases, two seeds each | 1.7 to 4.7% | under 3e-14 standard deviations | none | under 1e-15 |
| shop and teams, two seeds each | 0.1 to 0.6% | under 6e-14 standard deviations | none | none |
| school, two seeds | none | none | none | none |

Every table drew as many rows on both, every key and categorical took the same value, no cell went
blank on one side only, and no number changed its rank in its column: the differences are in the
last bits of numbers. Within this measurement the distributional promise holds and is close to
exact. It is one pair of machines; another processor may differ more.

**Linux digests depend on the processor's vector instructions.** GitHub's `ubuntu-latest`
runners are not all one processor. Eight runners sampled at once drew one set of bytes on the four
with AVX-512 (AMD EPYC 9V45, 9V74 and an Intel Xeon 6973P), where NumPy dispatches float64 math to
`X86_V4` and OpenBLAS to its SkylakeX kernels, and another, six prior draws moved by the last bits,
on the four without (AMD EPYC 7763: `X86_V3`, Haswell kernels). The digests are therefore stored by
platform and that level, `linux-x86_64-X86_V4` and `linux-x86_64-X86_V3`; `darwin-arm64` has no
level beyond NumPy's baseline. Both libraries move the bits: on an AVX-512
Intel Xeon 8370C, turning off NumPy's AVX-512 code (`NPY_DISABLE_CPU_FEATURES=X86_V4`) and
OpenBLAS's SkylakeX kernels (`OPENBLAS_CORETYPE=Haswell`) together drew exactly the `X86_V3` bytes,
and turning off OpenBLAS's alone drew a third set. Left alone, both choose from the same
instruction set, so NumPy's level names the set; forcing either library past its default may draw
bytes no key stores. Before this, the Linux fingerprint test passed or failed with the runner it
landed on ([#155](https://github.com/stanford-star/plurel/pull/155)). CI logs the processor before the suite.

**Linux digests are refreshed at releases.** Between releases most prior changes move draws, and
the Linux digests can only come from GitHub's runners, at whichever level each lands on, so pull
requests check `darwin-arm64` alone and Linux bytes are exact per release. Before a release, run
the [`measure`](.github/workflows/measure.yml) workflow until both levels have drawn, write their
digests into `test/fingerprints.json`, and tag: CI on a tag sets `PLUREL_RELEASE=1`, which checks
every stored platform.

## Tested environments

| Environment | Python and dependencies | Fingerprints | Suite |
|---|---|---|---|
| macOS 26.1, Apple M4 (osx-arm64), locally | pixi lock: Python 3.12.0, numpy 2.5.1, pandas 3.0.5, pyarrow 25.0.0, scipy 1.17.0, relbench 3.0.1 | match the `darwin-arm64` digests, which it wrote | passes |
| GitHub Actions `macos-latest` (osx-arm64) | the same pixi lock | match the `darwin-arm64` digests written locally: exact across these two Apple silicon machines | passes |
| GitHub Actions `ubuntu-latest` (linux-64) with AVX-512: AMD EPYC 9V45 and 9V74, Intel Xeon 6973P | the same pixi lock | match the `linux-x86_64-X86_V4` digests at the last release; 12 of 14 differ from `darwin-arm64` | passes |
| GitHub Actions `ubuntu-latest` (linux-64) without: AMD EPYC 7763 | the same pixi lock | match the `linux-x86_64-X86_V3` digests at the last release, which differ from `X86_V4` in 6 of 14 by the last bits | passes |
| GitHub Actions `ubuntu-latest`, wheel installed clean | Python 3.12 and 3.13, latest released dependencies | not checked: the smoke test and the recipes run, which promise no bytes | smoke and recipes pass |

No other platform, Python version or dependency set is claimed. Windows is untested. On a platform
with no stored digests the fingerprint test skips locally, printing its digests, and fails on CI.
