# Historical Baselines Summary (Distilled Reference)

Compact reference of completed single-object and multi-target baselines prior to purging bulky raw logs and archived experiment folders.

## 1. Single-Object ObjectNav (HM3D Dev 24 Episodes, Seed 100)
| Arm | Mode | SR | SPL | Notes |
| :--- | :--- | :---: | :---: | :--- |
| Original VLFM (`G0`) | `vlfm` | `15 / 24` (`62.5%`) | `0.3699` | Baseline reference; V0-Diagnostic (108 eps) exposed `98.07%` frontier-evidence spatial mismatch and `0.098%` persistence lock-in. |
| `N1c` Nav Backend | `astar_lookahead` | `~62.5%` | `~0.36` | Lower collisions than PointNav, but PointNav same-goal 2D A* stretch is `1.006–1.009` (`median 0.985`); PointNav retained for global transit. |
| `G1` Geo-NBV | `geo_nbv` | Strongest single-obj backbone | — | Pure geometric `frontier_probes` + $U_{\text{sp}}$ + 2D A* cost. |

## 2. Stage-1 Multi-Target Continuous Exploration (No-STOP, HM3D Dev 24, Seed 100)
Primary subset: $N_{\text{GT}} \ge 2$ ($n = 17$ episodes, `74` total same-floor GT instances).

| Arm | Mode | MT-AUC ($n=17$) | R@250 | R@500 | Avg TP | Precision | F1 | FP/ep | Coll/ep |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `M-G0` | `vlfm` | `0.2194` | `20.3%` | `38.6%` | `1.59` | `64.3%` | `46.6%` | `0.88` | `11.12` |
| `M-G1` | `geo_nbv` | `0.2689` | `26.5%` | `46.7%` | `2.06` | `60.3%` | `53.0%` | `1.35` | `6.94` |
| `M-SN` | `spatialnav_style` | `0.2745` | `28.7%` | `47.3%` | `2.18` | `60.7%` | `54.8%` | `1.41` | `8.12` |
| `M-D1` | `marginal_search` | `0.3208` | `33.3%` | `55.6%` | `2.53` | `72.9%` | `64.7%` | `0.94` | `11.47` |
| `M-D2` | `search_verify_full` | `0.3256` | `35.1%` | `53.1%` | `2.00` | `68.0%` | `54.8%` | `0.94` | `19.82`* |

*\*`M-D2` pre-fix `Ep 12` suffered a 437-step un-cooled `local_verify` collision lockup (`167` collisions, `-8 TP`), fixed in `SearchVerifyNBVPlanner` Subsystems A–C (`2026-12-24`).*
