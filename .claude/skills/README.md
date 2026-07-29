# Antigravity Skills Directory

This directory contains custom skills optimized for **Google Antigravity** (Gemini 3.1 Pro Low) running on **Windows 11 with Git Bash**.

## Creation Guidelines
Because this environment runs on Gemini 3.1 Pro Low, efficiency and tool optimization are key. When creating new skills:
1. Create a new folder for the skill: `.agent/skills/<skill-name>/`
2. Create a `SKILL.md` file inside that folder containing the markdown definition.
3. Ensure bash commands, paths, and patterns within the skill are perfectly compatible with **Git Bash on Windows 11**.
4. Keep the context concise. Favor specific, targeted MCP tools or scripts so that the agent does not get overloaded with massive logs.
5. In Antigravity, you can also define workflows in `.agent/workflows/<name>.md` and general rules. The ecosystem is highly extensible.

## Existing GitNexus Skills
- `exploring`: Navigate unfamiliar code using GitNexus.
- `debugging`: Trace bugs through call chains.
- `impact-analysis`: Analyze blast radius before code changes.
- `refactoring`: Plan safe refactors.
