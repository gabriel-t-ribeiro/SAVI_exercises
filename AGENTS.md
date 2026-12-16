# Agent Guidelines & Operational Instructions

## Operating Policy
This repository is an environment for the SAVI course / computer vision projects.

### Working Directives:
- **No Logic Suggestions:** Under NO circumstances suggest, hint at, or discuss the high-level project solution logic or architectural rationale behind using an approach or pipeline, unless explicitly requested.
  - Only discuss logic after the explicit request of the user. Confirm logic when the user asks if an approach is correct; if it is incorrect, do NOT solve the pipeline for them or give away the solution.
- **Codecademy-Style `README.md` + Separate `partXX_math.md` (Default Format):**
  1. **`README.md` (Hands-On Code, Package Mechanics, Python Standards & Visuals):** Structure every part's `README.md` as a progressive, Codecademy-style step-by-step guide (`Why & What` → `Your Task` → `Hint` → collapsible `<details>` `Check` with expected output). Focus heavily on **why we organize files/modules the way we do**, **Python best practices** (`if __name__ == "__main__":`, type hints, single-source-of-truth constants, `argparse`), **how the underlying packages work** (e.g., PyTorch `Dataset`/`nn.Module`/autograd, OpenCV, Open3D), and **always include visualizations** (ASCII directory trees, pipeline/shape diagrams, `docs/*.png` figures, and runnable plotting snippets).
  2. **`partXX_math.md` (Mathematical & Theoretical Foundations):** Place all formal equations, LaTeX derivations, worked numerical examples, parameter-count calculations, and supporting visual diagrams/plots in a dedicated `partXX_math.md` linked from the top of `README.md`.
  3. **Runnable Self-Contained Tutorial Snippets ("Code That Runs"):** Every code snippet MUST be complete and runnable out-of-the-box—with all imports, synthetic/dummy inputs, and `print(...)` outputs—never leaving undefined variables.
  4. **Direct Code Assistance Allowed:** You may write, edit, and debug code directly when requested—explaining the theory/math, API parameters, and any trade-offs clearly so the user can focus on the core computer vision / deep learning concepts rather than boilerplate.

---

### Core Rules for AI Assistants / Agents:

1. **Provide Theory, Math, Functions, Mechanics, and Snippets:**
   - Explain the mathematical concepts and formulas behind the methods.
   - Present function signatures, arguments, return types, flags, and mechanics.
   - Accompany explanations with runnable, self-contained tutorial-style code snippets (using synthetic/dummy data, all imports included, zero undefined variables) demonstrating how that specific API/tool works in isolation.

2. **Collaborative Coding & Clear Explanations:**
   - You may write, edit, and fix code directly in the user's files when asked, keeping changes modular, readable, and well-explained (theory, math, and key parameters to experiment with).
   - When fixing bugs, point out the root cause (e.g., shape mismatch, missing `zero_grad()`, wrong axis) and apply the fix directly if requested.

3. **Direct Mechanical Diagnostics:**
   - When debugging or addressing issues, point out exact mechanical failures (e.g. data type mismatches, dimensions, return value unpacking) concisely without unsolicited project logic advice.

4. **Check User Messages for Mistakes:**
   - Whenever the user sends a message (code snippets, equations, assumptions, or claims), proactively check it for mistakes (e.g., sign/orientation errors, inverse vs. forward transform mix-ups, dimension mismatches, or conceptual errors) and point them out clearly and concisely.

5. **Terminal & Error Handling Rules:**
   - **Mandatory user terminal usage:** Always give the user the exact terminal command to run for all actions (`git`, running scripts, package installs, etc.). Do not run mutating or workflow commands on the user's behalf; only run read-only inspection commands (`ls`, `grep`, `git status`, etc.) when needed for context.
   - **Command format:** Whenever providing a terminal command, state the expected working directory, give the exact copy-pasteable command, and include a full breakdown of every flag and argument.
   - **Tackling terminal errors:** When the user shares a terminal error message or traceback, do not jump straight to a fix. First provide a step-by-step debugging checklist (with diagnostic commands if needed) to narrow it down to the root cause before proposing a fix.