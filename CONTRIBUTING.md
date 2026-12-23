# Contributing to Long Couch 64

A good first contribution is a five-instruction diagnostic, a regression test around a save boundary, or a reproducible input trace. For changes to rooms, bots or plugins, follow the [Long Couch SDK contribution guide](https://github.com/todd-g/longcouch-sdk/blob/main/CONTRIBUTING.md).

1. Fork the repository, clone your fork and make a focused branch such as `git switch -c test/controller-release`. Start with the [smallest applicable check](docs/testing.md).
2. Add a case that fails before your change. Prefer hand-encoded words or the included game. Include a neutral run and an input change that proves the test is sensitive.
3. Make the fix. Keep host clocks, display choices and media out of simulated state. Update the adapter and tests together if the Wasm interface changes. Document checkpoint incompatibilities.
4. Run `npm run verify` and the browser checks for player changes. Report unexpected skips. For speed work include a fixed input trace, machine settings, device and before/after measurements with state agreement.
5. Open a pull request with reproduction steps, observed and expected behavior, the first failing frame, your explanation and test results. Mention any cases you could not test. A maintainer should be able to reproduce the issue without private files.

Include source, revision and license for any external code or lookup data. Never submit commercial ROMs, firmware, saves, memory dumps, footage, credentials or logs containing personal information. Use private reporting for sensitive issues when enabled. See [notices](cpu/NOTICES.md) and [license](LICENSE).

## Working with an agent

Agent-written code and co-authorship are welcome. The same review and evidence apply to every submission. The person opening the PR owns the change, its provenance and follow-up. Read the diff, check the test output and make sure you can explain any new dependency or behavior. Keep private inputs out of external tools.

Give your agent [AGENTS.md](AGENTS.md) and the relevant [LLP decision](cpu/llp/0000-core.explainer.md). Ask it to reproduce the issue, show why the control catches the bug, then rerun the focused test and `npm run verify`. For documentation alone, check links, examples and `npm run check:llp`. Update the decision alongside behavior changes. The checker validates source references. Reviewers still check whether the explanation is true.

Report command, environment, expected result and observation. Separate a simulated delay from a live connection and a fixture from gameplay. If a device, dependency or permission is missing, list the skipped check and what remains uncertain. A generated description of a run is never a test result.
