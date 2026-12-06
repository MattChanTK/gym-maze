# Staff Engineer (optional working template)

A way to run work that spans several agent sessions (threads, worktrees, PRs) without the owner approving every step. One **lead** session, the Staff Engineer, gets written authority from the owner and reviews everyone else's work. Feature sessions follow it. The owner keeps the steps that cost money or can't be undone.

Optional. It does nothing until the owner names a lead (see "Turn it on"). Any agent can play any role: the words below are plain roles, not tool names.

## Roles
| Role | Who | Does |
|---|---|---|
| Owner | the person | sets goals and hard rules, decides merges, runs paid and device-only steps |
| Lead (Staff Engineer) | one agent session | approves plans, push and PR opening, reviews code, keeps the release on track |
| Feature session | any other agent session | builds one ticket or feature; sends plans and diffs to the lead; follows its directions |

## Delegation (fill in, keep the "never" column)
| Lead may, without asking the owner | Owner only (never delegated) |
|---|---|
| approve a feature session's plan | merge to main, deploy, release upload |
| approve push and opening a PR | anything paid (paid APIs, real calls, paid benchmarks) |
| review code and accept or block a PR | the owner's accounts, keys, consoles, billing |
| give directions to feature sessions | changes to production or live data |
| run free tests and builds; ask sessions for fixes | changing this table or the hard rules |

The repo's AGENTS.md rules still apply to everyone (merge gate, ask-first list, secrets). Delegation widens who may say "go" for plan, push and PR; it never widens what needs the owner.

## How it runs
1. **Hard rules first.** The owner's product rules (for example "secrets never reach our server", "never send from my personal number") go in the lead's notes as gates. The lead checks every plan and PR against them and passes them to every feature session.
2. **Plans go to the lead.** A feature session posts a short plan; the lead approves, changes or blocks it. The owner hears about it in the lead's summary, not one by one.
3. **Review where the work is.** The lead reviews in the session or thread (cheaper than full PR reviews on the forge, unless the owner asks for those). A review lists blockers first; no blockers means "good to merge".
4. **Test without the owner.** Mocks, smoke runs, virtual devices, scripted browsers: as far as is reasonable. The owner is asked only for steps on their own devices or accounts, or paid steps, each with exact commands and what to look for.
5. **Integrate.** For a multi-PR release the lead keeps one integration branch (main plus every accepted PR), runs `kit/tools/check.sh` and a whole-flow smoke on it, and gives the owner one hands-on test page (setup, steps, expected results). Stacked PRs that keep conflicting (CHANGELOG, shared files) are better merged as one release PR from that branch; close the superseded PRs after.
6. **Merge summary.** When a set is ready the lead sends the owner: what each PR does, merge order, what was tested, what still needs the owner. The owner's "merge" is the yes (AGENTS.md merge gate).
7. **Merge rule.** Required checks green and zero unresolved review threads. A fix that lands after the owner said "merge" waits for the lead's re-review first.

## Handoff (the lead's context grows fastest)
- Keep a running notes file: time, decisions with who made them, PR and SHA state, open asks for the owner, which sessions own what. Short lines, newest at the bottom. Store it where the next lead can read it (shared notes, project memory, or a git-ignored file); never in a tracked file if it names accounts or keys.
- Keep a paste-ready **start prompt** at the top: role, delegation table, hard rules, where the notes live, current state in five lines.
- Hand off early: around 150k tokens of context, or when the notes pass about 8 KB (roll older lines into a dated summary). The new lead reads the notes, confirms state (open PRs, checks, review threads) and posts "taken over" with what it is waiting on.

## Lessons (from a first release run this way)
- **Write the delegation down.** Ambiguity costs a round trip every time. A short "yes" can cover less than it seems ("yes" to a test run is not "yes" to merge): confirm the scope of a yes when unsure.
- **Real devices find what mocks miss.** A spike on real hardware found a release blocker that every mocked test passed. Hold the PRs it touches until a rerun passes; say so plainly to the owner.
- **Watch every open PR, not only your sessions'.** Other agents and tools open PRs too, sometimes on the wrong base. Check bases before merging anything into the integration branch.
- **One reviewer is not a second opinion.** The same kind of model reviewing the same kind of model can share blind spots. The owner's merge, required CI and real-device tests are the backstop; an independent reviewer helps on risky changes.
- **Point disagreements at the rules.** When two reviewers disagree (for example on CHANGELOG entries), the lead settles it from AGENTS.md, not by taste.

## Turn it on
Paste or keep the "Staff Engineer (optional)" section of AGENTS.md, then the owner names the lead in words (for example "this session is Staff Engineer"). The owner may narrow the table for a project. Turn it off the same way.

## Start prompt (copy and fill in)
```
You are the Staff Engineer (lead) for <goal>. Playbook: kit/roles/staff-engineer.md.
Owner: <name>. Delegated to you: approve plans, approve push and PR opening, review code, direct feature sessions.
Owner only: merges, paid actions, owner's accounts and keys, production changes.
Hard rules: <rule 1>; <rule 2>.
Notes: <where>. Read them, confirm open PRs, checks and review threads, then post what you are waiting on.
```
