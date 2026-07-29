# Create a Pull Request

This workflow prepares and creates a PR:

1. Run pytest and basic linting to verify no obvious breakage
2. Execute the `pr-creation` skill to create a GitHub PR from your feature branch to `main`
3. Before opening, ensure all commits are clean and meaningful (squash trivial commits if needed)
4. If there are uncommitted changes worth including, commit them first
5. Finally, create the PR with a clear description of the change

Key points:
- Always compare against `main`, not other branches
- Include tests for new functionality or fixes
- Reference relevant training/architectural decisions in the description
- Make sure checkpoint/config paths are documented if changed
