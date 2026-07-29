# Create a new branch

To create a new branch, ensure you're on main and it's up-to-date with latest changes.

Then create the branch with an appropriate prefix:

- feature/ for new architectures or capabilities (e.g., feature/attention-layer-temporal)
- fix/ for bug fixes (e.g., fix/encoder-checkpoint-mismatch)
- refactor/ for code refactoring (e.g., refactor/training-logger)

Branch names should follow: `<prefix>/<short-description>`

Example: `feature/multi-head-attention-temporal` or `fix/cuda-oom-on-large-envs`

After creating the branch, you can proceed with implementation planning or directly start coding depending on complexity.
