# Development workflow

## Branches and pull requests

Keep `main` stable. Use one descriptive branch per development task, with prefixes
such as `feat/`, `fix/`, `docs/`, or `chore/`. Keep each pull request focused on a
single task and integrate reviewed changes through squash merging.

1. Define the task scope and check the working tree for existing changes.
2. Create a task branch from the latest stable `main`.
3. Implement the change and update relevant documentation.
4. Run available tests and checks; inspect the complete diff, including new files.
5. Open a pull request describing the changes and validation performed.
6. Address review feedback, rerun affected checks, and squash merge after approval.

Do not commit directly to `main` or rewrite its published history. Coordinate any
task-branch history rewrite with reviewers; use `--force-with-lease` rather than
unrestricted force pushing when a rewrite has been agreed.

## Commits

Use Conventional Commits: `type(optional-scope): concise description`.
Supported types are `feat`, `fix`, `docs`, `test`, `refactor`, `chore`, and `ci`.
Each commit should contain one coherent change and describe the change itself.

Examples:

- `chore: initialize project structure`
- `docs: add project overview`
- `feat: implement fraud detection baseline`
- `test: add validation tests`
- `fix: handle missing values`

Preserve accurate contributor identities and attribution.

## Code and validation

Follow PEP 8, use descriptive names, and add type hints and docstrings to public
Python functions. Keep local acquisition and structural auditing in simple scripts.
The planned analysis workflow uses `01_eda.ipynb`, `02_model_experiments.ipynb`, and
`03_final_submission.ipynb`; the final notebook must run independently on Kaggle.
Prefer small changes and introduce dependencies only when needed.

For documentation changes, verify relative links, planned-versus-current claims,
and the complete diff. Run `git diff --check` before committing. Review new files
and notebook outputs for credentials, restricted data, and generated artifacts;
ignore rules do not protect files already tracked.

Install the locked development environment and run pytest, Ruff linting, and the
formatting check using the [README commands](../README.md#installation-and-development).
Add meaningful tests for changed behavior, using synthetic fixtures when data is
needed, and report skipped or unavailable checks. GitHub Actions runs these checks
on pull requests targeting `main` and pushes to `main`. Local passes do not establish
that a hosted workflow has passed; inspect its completed run before merging.

## Experiments and documentation

Document data provenance, dependency versions, configuration, seeds, split design,
code revision, reproduction commands, metrics, and limitations. Fit learned
transformations within training folds and review entity, duplicate, and temporal
leakage risks. Keep held-out evaluation separate from model selection.

Write documentation in professional English. Keep the README aligned with the
implementation, label unfinished work as planned, and report results only with
supporting evidence. Store local data and generated artifacts in ignored paths;
commit only redistributable documentation and small synthetic test fixtures.
