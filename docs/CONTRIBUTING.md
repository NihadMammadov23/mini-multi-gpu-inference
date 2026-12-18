# Contribution Workflow

## Branches

| Branch | Purpose | Who |
|---|---|---|
| `main` | Always builds and passes tests. Protected: no direct pushes. | both via PR |
| `feature/<topic>` | One task from the roadmap | owner |
| `fix/<topic>` | Bug fix | anyone |
| `docs/<topic>` | Report, README, docs only | anyone |

Planned feature branches:

| Nihad Mammadov | Huseyn Aliyev |
|---|---|
| `feature/cuda-kernels` | `feature/hf-reference` |
| `feature/single-gpu-inference` | `feature/weight-conversion` |
| `feature/kv-cache` | `feature/tensor-parallel` |
| | `feature/benchmarking` |

Create a branch only when you start the task, and always from an up-to-date `main`.
Delete it after merge. Keep branches short-lived (a few days at most) to avoid painful merges.

## Everyone commits as themselves

Each of us works in our **own clone**, signed in to our **own GitHub account**,
so the history shows who did what. Set this once, before your first commit:

```bash
git config --global user.name  "Huseyn Aliyev"
git config --global user.email "<the email verified on YOUR GitHub account>"
git log -1 --format='%an <%ae>'   # check after your first commit
```

GitHub links a commit to an account by its **email**, so it must be one that is
verified under *GitHub → Settings → Emails*.

On a **shared machine or shared cluster login**, never use `--global`. Set
`user.name` / `user.email` inside your own clone (`git config user.name ...`),
and push with your own SSH key:

```bash
git config core.sshCommand "ssh -i ~/.ssh/id_ed25519_huseyn -o IdentitiesOnly=yes"
```

## Daily loop

```bash
git switch main && git pull
git switch -c feature/cuda-kernels        # or: git switch feature/cuda-kernels && git rebase main
# ... work, commit small logical steps ...
git push -u origin feature/cuda-kernels
# open a PR on GitHub, request review from your teammate
```

## Commit messages: Conventional Commits

```
<type>(<scope>): <imperative summary, max ~70 chars>

<optional body: WHAT changed and WHY, wrapped at 72 chars.
Mention test results / numbers when relevant.>

Refs #<issue>
```

**Types:** `feat` new functionality · `fix` bug fix · `test` tests only ·
`perf` speedup · `refactor` no behavior change · `docs` · `build` Makefile/deps ·
`chore` housekeeping · `bench` benchmark results/scripts

**Scopes:** `kernels`, `model`, `kv-cache`, `weights`, `tp`, `nccl`, `scripts`, `tests`, `bench`, `profiling`, `report`

Good:
```
feat(kernels): implement warp-per-row layernorm kernel

One warp handles one row of C=768; mean and variance use warp
shuffles in a single pass. Max abs error vs CPU reference: 2.4e-6.

Refs #7
```
```
fix(tp): add row-parallel bias only after AllReduce
```
```
bench: add decode latency for 1/2/4 GPUs at batch 1-32
```

Bad: `update`, `fixed stuff`, `wip`, `final version 2`.

Rules of thumb:
- One logical change per commit. If the summary needs "and", split it.
- Never commit something that breaks `make`.
- Never commit weights, `build/`, `.nsys-rep` traces (the `.gitignore` handles this).

## Pull requests

- Title in the same format as a commit message.
- Fill in the PR template: what, why, how you tested, numbers.
- The **other** developer reviews. Author merges after approval.
- Use **"Squash and merge"** for small PRs (one clean commit on `main`) and
  **"Create a merge commit"** for large ones where the individual commits tell a story.
- Link the issue: `Closes #12` in the PR description.

## Issues and the project board

Create one GitHub issue per roadmap item (use the "Task" template) and assign the
owner. Use a GitHub Project board with columns *Todo / In progress / In review / Done*.
It shows progress at the demo.

## Tags

- `v0.1-midterm`: state of `main` shown at the 21 December demo
- `v0.2-single-gpu`: single GPU matches HF
- `v0.3-tp2`, `v0.4-tp4`
- `v1.0`: final submission

```bash
git tag -a v0.1-midterm -m "Midterm demo: foundation, reference, kernels"
git push origin v0.1-midterm
```
