# Instructions for this fork

These rules are the fork's own. Read them next to [AGENTS.md](AGENTS.md): where the two
disagree, this file wins. Per-machine notes still go in `AGENTS.local.md`, which stays
git-ignored and wins over both.

## Commit messages

Do not put attribution in a commit message: no `Assisted-by:`, no `Co-authored-by:`, no
footer naming an agent. The message describes the change and nothing else.

The `Assisted-by: <assistant name>` rule in AGENTS.md is for commits that go to
ggml-org/llama.cpp. Add it only when the owner asks for it in the current conversation,
and never to a commit of a fork branch. Finding such a trailer already in the history of
a branch is not a reason to write another one - the ones that are in this branch were
added by mistake.

A rules file and a request from the owner are not the same thing. When they disagree, ask
before committing.
