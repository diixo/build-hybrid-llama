# Codex project instructions

Read and follow [`AGENT_GUIDE.md`](AGENT_GUIDE.md) for shared project rules.

Codex-specific setup:

- Project-scoped approval and workspace sandbox defaults are in `.codex/config.toml`.
- Reusable Codex skills are in `.agents/skills/`.
- The Claude Code hook under `.claude/` is not used by Codex. Codex uses its own approval and sandbox settings.

## Parallel work in Codex

Only the main agent delegates. Subagents follow their assigned role and return findings to the main agent. Respect the user's scope, source restrictions and requests to work solo.

1. **Plan.** Use `$plan` for non-trivial work. Define acceptance criteria, independent questions and the files in scope. If asked only for research, planning or review, keep the task read-only.
2. **Research in parallel.** For non-trivial tasks with independent questions about sources and code, spawn [Researcher](.codex/agents/researcher.toml) (`researcher`) and [Code Researcher](.codex/agents/code_researcher.toml) (`code_researcher`) together. Give each a specific question and ask for evidence and gaps. Both work read-only. Pass relevant implementation links from the Researcher to the Code Researcher for verification. Reconcile their findings before making decisions that depend on them.
3. **Implement and verify.** The main agent acts as [Developer](.codex/agents/developer.toml) by default. If delegating implementation to `developer`, hand over the agreed scope and evidence and stop editing until it returns. Keep one writer. Follow the test-first rules in `AGENT_GUIDE.md` and run `$quality-gate`.
4. **Review independently.** For non-trivial changes or an explicit independent review, spawn a fresh [Reviewer](.codex/agents/reviewer.toml) (`reviewer`) once the diff is stable. Supply acceptance criteria, the full change including new files, and check results. The reviewer uses `$reviewer` read-only. Evaluate findings yourself. For implementation tasks, have the Developer address confirmed issues, rerun affected checks and request a second look at fixes.
5. **Report.** Summarize who did what, which evidence informed the change, what passed and what remains unverified.

For a small, self-contained change, work locally and use `$reviewer` yourself unless the user requests delegation. If capacity is limited, run roles in sequence. If subagents are unavailable, apply the relevant role instructions locally. Label any self-review as such. Read-only role instructions and skills do not change the session's sandbox or approvals.
