# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Key Technology Choices

- **Package Manager**: `uv` (Astral's Rust-based package manager, NOT pip or poetry)
- **Data Processing**: Polars (NOT pandas) - chosen for performance
- **ML Library**: scikit-learn

## Common Commands

### Environment Setup
```bash
# Install dependencies (uses uv.lock for reproducibility)
uv sync

# Add a new dependency
# 1. Edit use `uv add` to add new dependencies. Never use `pip`.
```

### Running Code
When running python code, use `uv run` instead of `python`.


## Code Architecture

### Code Organization
- Keep generic utilities in `src/core/`
- Use `research/` for exploratory analysis and project-specific scripts
- Organize research by project subdirectories
- Place datasets in `data/`

## Development Notes

### Adding New Analysis
1. Create a blank Jupyter notebook in a project-specific subdirectory of `research`.
2. Write code to perform basic exploratory data analysis.
3. Run the cells in the notebook.
4. Evaluate the outputs from the notebook.
5. Add a high level summary with next steps at the top of the notebook in a markdown cell. These should only be based on the outputs from the notebook.
