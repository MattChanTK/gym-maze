# Changelog

Newest first. Each entry: date, what was built, decisions, lessons, commit hashes. Older entries: `docs/changelog/`.

## 2026-12-07 kit v1.7.3
- kit/ updated v1.7.1 -> v1.7.3 (daily bot): v1.7.2 test-only (`test_setup_mac_runner.sh`, kit/ops not installed here); v1.7.3 `lane_shared.list_user_logs()` + tests (QA dashboard logs list). check.sh pass.
- No repo change needed.

## 2026-12-06 kit v1.7.1
- kit/ updated v1.6.1 -> v1.7.1 (daily bot): v1.6.2 optional `kit/roles/staff-engineer.md`; v1.7.0 `ci_runner.sh pick` (Mac when online, GitHub when not); v1.7.1 runner fail-safe, shared lane folder (`lane_shared.py`). check.sh pass (13 tests).
- No repo change needed. Not taken: tests.yml `where` job (self-hosted, CI stays GitHub-hosted); AGENTS.md Staff Engineer section (rules file needs maintainer).

## 2026-12-05 kit v1.6.1
- kit/ updated v1.6.0 -> v1.6.1 (daily bot): iOS select_xcode.sh SIGPIPE fix, check.sh runs its new test (skips without kit/ios). check.sh pass (13 tests).
- No repo change needed: gym-maze has no kit/ios.

## 2026-12-04 kit v1.6.0
- kit/ updated v1.4.0 -> v1.6.0 (daily bot): v1.5.0 path lanes renamed suites (`suites.conf`, ci_suites.sh, `CI_SUITES_*`); `KIT_ATTRIBUTION` blank adds no trailer. v1.6.0 `suites.conf` folder ownership (`owns`/`uses`/`ignore`/`always`), `ci_suites.sh why`. check.sh pass (13 tests).
- No repo change needed: gym-maze has no lanes.conf/suites.conf, no `CI_LANES_*`. Not taken: suites.conf + tests.yml env (opt-in, .github needs maintainer).

## 2026-12-03 kit v1.4.0
- kit/ updated v1.3.0 -> v1.4.0 (daily bot): v1.3.1 commit.sh no Co-authored-by unless `KIT_ATTRIBUTION`; v1.4.0 optional `lanes.conf` path lanes (ci_lanes.sh). check.sh pass (13 tests).
- Not taken: `lanes.conf` + tests.yml `CI_LANES_*` env (opt-in, .github needs maintainer); v1.3.1 AGENTS.md test-rule line (rules file needs maintainer).

## 2026-12-02 kit v1.3.0
- kit/ updated v0.6.2 -> v1.3.0 (daily bot), `--no-ops` (no dashboard/runner add-on). check.sh pass (13 tests).
- v1.0.0 needs agent rules in AGENTS.md: `kit/tools/agent_rules.sh` moved CLAUDE.md -> AGENTS.md, CLAUDE.md now a symlink. Text unchanged. Maintainer OK 2026-12-02.
- Not taken: tests.yml template changes (lane.sh, self-hosted). CI stays GitHub-hosted.

## 2026-12-01 "maintainer" role name
- CLAUDE.md, docs/AUTOMATION.md, docs/GLOSSARY.md: owner's name -> "maintainer" (new glossary row). Bot assigns the repo owner instead of a hard-coded login. LICENSE, setup.py author and old changelog entries unchanged.

## 2026-11-30 kit v0.6.2
- kit/ updated v0.5.0 -> v0.6.2 (daily bot): lint_ops.py, protect_main.sh (branch ruleset, dry-run default), run_kit_test.sh (kit self-tests in clean env). check.sh pass (13 tests).
- Not run: `protect_main.sh --apply` (changes live repo settings; needs Matthew). No .github/ or CLAUDE.md change.

## 2026-11-29 Bot: no daily log on #30
- docs/AUTOMATION.md: bot no longer comments on issue #30; reports only in its run reply. Scheduled task prompt updated to match. #30 left as is.

## 2026-11-29 kit v0.5.0
- kit/ updated v0.4.2 -> v0.5.0 (daily bot): mac_runner.sh private-repos-only (+ test_mac_runner.sh), push.sh refuses public repo with local runner, project-neutral wording. check.sh pass (13 tests).
- Not taken: new `tests.yml` template (CI stays GitHub-hosted as is) and the template CLAUDE.md merge-gate line ("merge" on a PR = merge once green). CLAUDE.md edits need Matthew.

## 2026-11-28 Bot: no new issues, no self-hosted CI
- docs/AUTOMATION.md: bot never opens issues; logs on #30 only (no pinning). Self-hosted Mac CI rejected (public repo; fork PRs could run code on the Mac); #31 closed.

## 2026-11-28 kit v0.4.2
- kit/ updated v0.3.2 -> v0.4.2 (daily bot): kit_env.py (Python tools load kit.env themselves), mac_runner.sh, lane owner + multi-repo QA dashboard. check.sh pass (13 tests).
- Not taken: v0.4.0 self-hosted Mac `tests.yml`. gym-maze keeps ubuntu-latest CI; `.github/` edits need Matthew.

## 2026-11-27 kit v0.3.2, no iOS add-on
- kit/ updated -> v0.3.2 (cf27276) and kit/ios removed: gym-maze is not an iOS app. From v0.3.2 kit.sh update keeps kit/ios out of projects without it. check.sh pass.

## 2026-11-27 kit v0.3.1
- kit/ updated v0.2.1 -> v0.3.1 (a004a2d): qa.sh, QA dashboard, layout_rules, iOS layout/release tools, shared lanes; template drops docs/company. check.sh pass (13 tests).

## 2026-11-27 Remove docs/company
- Deleted docs/company/ (MINUTES.md, STRUCTURE.md) and the MINUTES line in CLAUDE.md: not needed (Matthew). Decisions live in this changelog. Same change in dev-kit PR #4 (v0.3.1).

## 2026-11-27 Daily maintenance bot
- Added docs/AUTOMATION.md: runbook and guardrails for a daily scheduled Claude session (health check, kit updates, issue/PR triage, `needs-approval` label, pinned "Bot daily log" issue).

## 2026-11-27 v1.0: move to gymnasium, add LICENSE
- Old `gym` is unmaintained and `numpy<2` has no Python 3.13 wheels, so v0.5 pins could not install cleanly on current Python. Moved to `gymnasium>=1.0`, any numpy, Python 3.8+.
- API now gymnasium style: `reset(seed=, options=)` returns `(obs, info)`; `step` returns `(obs, reward, terminated, truncated, info)`; `render_mode` in the constructor, `render()` no args. `enable_render` kept as alias. Default is now headless (no window unless `render_mode` set).
- `reset(options={"start": (x, y)})` (#12). Obs dtype int64 to match observation_space. gymnasium `check_env` added to tests.
- Added MIT LICENSE (#17). setup.py version 1.0. CI on Python 3.13.
- Tested: gymnasium 1.0.0 and 1.4.0, numpy 2.5, Python 3.13, 12 tests pass with UserWarning as error.

## 2026-11-27 Open PR cleanup + dev-kit v0.2.0
- dev-kit v0.2.0 installed (kit/, CLAUDE.md, docs/, tests workflow).
- From PR #22 (lcdbezerra): README uses real env ids; numpy int actions accepted; obs returned as copies. Dropped its pickle maze loader and exact pins; pins now `gym<0.26`, `numpy<2`.
- From PR #15 (Kuzat): `maze-random-custom-v0` / `MazeEnvRandomCustom`, `zero_step_rewards`, `env.restore()`, int obs. Dropped its setup.py url/version change and README CRLF rewrite.
- Fixes #20 (replaces PR #21, JupiLogy): `enable_render=False` no longer crashes in `render()`; returns None.
- PR #18 closed (IDE files, unrelated scripts).
- Added tests/test_maze_env.py. setup.py version 0.5.
