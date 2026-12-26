# Shared agent guidelines

These rules apply whether the repository is being changed with Claude Code, Codex, or by a person.

## Before changing code

- Read the relevant implementation, tests, and documentation first.
- Confirm the requested behavior and identify observable acceptance criteria.
- For multi-file or ambiguous work, make a short plan. Ask the user when a product or safety decision cannot be inferred.
- Preserve unrelated working-tree changes.

## While working

- Prefer the smallest complete change and reuse existing project patterns.
- Do not add dependencies unless the task needs them.
- Do not expose secrets, disable checks, or run destructive commands.
- Write the test for a behavior change first and confirm it fails for the right reason; update directly related documentation.
- Keep error handling explicit; do not hide failures behind success-shaped fallbacks.
- Record important design decisions as ADRs (`docs/adr/0000-template.md`).

## Before handing off

- Run the narrowest relevant tests, then broader checks if needed, and check how many tests actually ran.
- For behavior changes, do a mutation check: break the protected code on purpose, confirm the test fails, restore it.
- Review the diff for regressions, accidental files, and unrelated changes.
- Report what changed, the exact checks and their results, and any remaining limitations. Claim nothing the checks did not show.
- Open pull requests with `.github/pull_request_template.md`.

## Repository checks

- Use Python 3.12 with `python -m pip install -r requirements-cpu.txt` in a dedicated CPU environment.
- Verify collection with `python -m pytest --collect-only -q tests --require-core-tests`.
- Run `python -m pytest -q tests --require-core-tests --junitxml=results.xml`.
- For a targeted run omit `--require-core-tests` and specify a test path. Keep `test_hf.py` out of offline CI.
- GitHub Actions runs the tests on pushes and pull requests. On failure, the first errors appear as annotations (`tools/ci-annotate.sh`), readable with `gh run view <run-id>` even without admin rights to the job logs.

## Working with GitHub

- Use the `gh` CLI for pull requests, CI status and logs (`gh run watch`, `gh run view --log-failed`). Unauthenticated API calls are limited to 60 per hour, which polling CI exhausts quickly.
- If the CI workflow cancels in-progress runs on a new push (`concurrency: cancel-in-progress`), do not push to a branch, main included, while a run you need as evidence is still going: the push cancels it, and the commit it was checking then has no complete CI result.
- Delete a branch, remote or local, only after its merge succeeded and you have checked it: push main, fetch, and confirm that `origin/main` contains the branch's commits (`git merge-base --is-ancestor <branch> origin/main`, or after a rebase, that `git diff <branch> origin/main` shows only the commits main gained). Run the delete as its own step, never chained after the merge or push, so a failed merge cannot delete the only remote copy.
- The command safety hook also inspects commit messages passed on the command line; a message that mentions a destructive command is blocked. Write such messages to a file and commit with `git commit -F <file>`.
