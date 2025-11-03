# Copilot Custom Instructions — Implicit Neural Representations (INRs)

## Project Overview
- Scope: Implicit neural representations for **1D / 2D / 3D** signals.
- Tasks: single-signal reconstruction, space/shape learning, denoising, and combating **spectral bias**.
- Emphasis: **PyTorch** implementations of baseline and custom models including **SIREN** and **WIRE**, with correctness verified against trusted repos and papers.

## Stack & Environment
- Framework: **PyTorch**
- Documentation: **Sphinx** (use reStructuredText docstrings)
- Execution: **do not include local run commands**. Assume code will be copy-pasted into **Kaggle** notebooks/cells.
- Plots: use **matplotlib** (no cv2)
- Testing: do not create unit tests , but ensure metrics and plots are always used specially to compare spectral bias and reconstruction quality ( trivial and non trivial metrics / plots )
- Code analysis : Always run Static code analysis to make sure the code implemented looks code

## Coding Style
- Follow **PEP 8**.
- **No unnecessary comments.** Only comment **special instructions/lines** that are nontrivial, surprising, or safety-critical.
- Prefer explicitness over magic. Small, composable functions.
- Type hints for all public APIs.
- Use `torch.manual_seed` control points in examples.
- Make the code modular and reusable but robust and simple

## Documentation Rules (Sphinx)
- Every public class/function must have an rST docstring with:
  - **Summary line**, **Args**, **Returns**, **Raises**, **Notes**, **References** (when applicable).
- Provide **usage snippets** that can be pasted into Kaggle cells.
- Module docstrings should state assumptions (grids, units, normalization).
- Add references to original papers/repos when applicable.

**Docstring template (rST):**
```python
def example(x: torch.Tensor) -> torch.Tensor:
    """
    Brief summary in one line.

    :param x: Input tensor of shape ``(B, ...)`` normalized to ``[-1, 1]``.
    :returns: Output tensor with the same leading batch dimension.
    :raises ValueError: If ``x`` is not floating point.
    :notes: Uses cosine features for anti-spectral-bias regularization.
    :references:
        - Sitzmann et al., 2020 (SIREN)
        - Relevant WIRE paper/repo
    """