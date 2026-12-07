# Contributors

This repository is a **mirror** of [Radiance](https://codeberg.org/StillDeadcode/radiance)
plus one port branch. The git history is upstream's, so almost every author below is an
upstream contributor — not a contributor to the RDNA3 port.

| | commits |
|---|---:|
| total in this repository | **1 330** |
| upstream Radiance (74 distinct authors) | 1 325 |
| the RDNA3 port itself (`hushiyang111-lang`) | **5** |

GitHub shows a smaller number on the Contributors page (37) because most upstream authors
commit with a `@noreply.codeberg.org` address that GitHub cannot link to an account.

## Upstream authors — top 30 by commit count

| # | author | commits |
|---:|---|---:|
| 1 | keptn42 | 177 |
| 2 | Constantin | 100 |
| 3 | mici81 | 95 |
| 4 | baKon | 75 |
| 5 | gearwave00001 | 71 |
| 6 | C_Tamas | 60 |
| 7 | fl0l0u | 60 |
| 8 | Memoria (Noblistic) | 59 |
| 9 | Deadcode | 55 |
| 10 | Nunze | 49 |
| 11 | Ashlyn | 46 |
| 12 | AnimusNull | 39 |
| 13 | Code000 | 37 |
| 14 | StillDeadcode | 35 |
| 15 | DokterSmol | 34 |
| 16 | rkcth | 34 |
| 17 | Brandon Bertelsen | 25 |
| 18 | eddie168168 | 21 |
| 19 | Malic Zilyas | 18 |
| 20 | testeddoughnut | 17 |
| 21 | Juup | 15 |
| 22 | zivius | 14 |
| 23 | Asim Siddiqui | 11 |
| 24 | sfjes | 10 |
| 25 | Alex | 9 |
| 26 | squarecylinder | 9 |
| 27 | zihaomu | 9 |
| 28 | Adam Zhang | 8 |
| 29 | Dustin Ewan | 8 |
| 30 | d | 8 |

These 30 account for 1 208 of the 1 325 upstream commits. The remaining 44 authors, and the
authoritative list, are at the upstream project:

- <https://codeberg.org/StillDeadcode/radiance>
- <https://codeberg.org/StillDeadcode/radiance/activity/contributors>

Attribution is preserved in every commit: `git shortlog -sn --all` reproduces the table above,
and `git log --author=<name>` shows the original work.

## The port

Seven files were written or ported here, one rewritten repeatedly, five commits:

| commit | what |
|---|---|
| `f456efbd` | the port itself: `hc_enter`, `hc_write`, `qsa_score` (v1), `hc_read`, `mtp_enter`, `block_size=4` attention, layout hooks, row registration |
| `5f810014` | `docs/port/QUICKSTART.md`, `docs/port/setup.sh` |
| `6282d113` | `qsa_score` v5/v6/v7 sync, fused `hc_write_read`, docs refresh |
| `500965b1` | landing README points at the port |
| `1fbef36a` | provenance |

Derived work, not authorship: the kernels follow upstream's op contract (`docs/OPS.md`) and the
`libhalo` ports began as renamed copies of upstream sources, as `docs/port/PATCHES.md` records.

## Licence

Apache-2.0. `LICENSE` and `NOTICE` are upstream's, unchanged. Copyright in the upstream code
belongs to Deadcode and the radiance contributors; the port files carry the same licence.
