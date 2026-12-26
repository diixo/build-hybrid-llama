---
name: quality-gate
description: Verify a software change with focused tests, diff inspection, and a concise delivery report.
---

Run this workflow after implementation:

1. Read the changed files and inspect the complete diff.
2. Select the narrowest test or lint command covering the behavior. Run it and wait for its result. Check how many tests actually ran: a test runner can report success after finding no tests.
3. Mutation check for behavior changes: temporarily break the code the new test is meant to protect (invert a condition, drop a step), confirm that the mutant was really applied (the diff shows it; a text replacement can silently miss, for example on CRLF line endings) and that any build step with it succeeded (otherwise the tests run old code), confirm that the test fails for that reason, then restore the code and confirm the diff no longer contains the break. If the code is built, rebuild after restoring it, before running any other check: the build still holds the last mutant, and tests run against it report failures, or passes, that the real code does not have. A test that still passes against broken code proves nothing, and neither does a passing run against a mutant that was never applied. Run the tests against a mutant with a time limit: a mutant can make the code hang instead of fail (a lost wake-up, an endless retry), and that counts as caught only if a timeout ended the run; without one the check just hangs.
4. If checks fail, diagnose the cause and fix only issues related to the change; rerun the checks.
5. Check for accidental files, unrelated edits, missing docs, and unsafe generated output.
6. Report the change, exact commands and outcomes (including the mutation check), and any remaining limitations, such as platforms not covered locally. Never claim a check passed if it was not run.
