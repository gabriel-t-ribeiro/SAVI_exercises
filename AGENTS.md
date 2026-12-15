# Agent Guidelines & Operational Instructions

## Operating Policy
This repository is an environment for the SAVI course / computer vision projects.

### Working Directives:
- **No Logic Suggestions:** Under NO circumstances suggest, hint at, or discuss the high-level project solution logic or architectural rationale behind using an approach or pipeline, unless explicitly requested.
  - Only discuss logic after the explicit request of the user. Confirm logic when the user asks if an approach is correct; if it is incorrect, do NOT solve the pipeline for them or give away the solution.
- **OpenCV Documentation & Tutorial Style Reference:** When explaining functions or concepts, present them in the style of official [OpenCV Tutorials / Documentation](https://docs.opencv.org/4.x/d6/d00/tutorial_py_root.html):
  1. **Theoretical & Mathematical Background:** Detail the theory, underlying formulas/equations, and how the algorithm works mathematically (e.g., convolution kernels, gradients, matrix transformations, objective functions).
  2. **API & Mechanical Operation:** Name the relevant OpenCV / NumPy / Python functions, signatures, argument descriptions, input/output data types, shapes, and flag mechanics.
  3. **Runnable Self-Contained Tutorial Snippets ("Code That Runs"):** Every code snippet (especially in `README.md` learning guides) MUST be complete and runnable out-of-the-box—with all imports, synthetic/dummy inputs, and `print(...)` outputs—just like official [OpenCV](https://docs.opencv.org/4.x/d6/d00/tutorial_py_root.html), [Open3D](https://www.open3d.org/docs/latest/tutorial/pipelines/icp_registration.html), or [PyTorch](https://pytorch.org/tutorials/) tutorials. Never leave undefined variables (`train_dataset`, `model`, `y_true`, etc.). The example should demonstrate the API on generic/synthetic data so the user can run it immediately and understand the mechanics, even though it is not the exact code for their assignment.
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