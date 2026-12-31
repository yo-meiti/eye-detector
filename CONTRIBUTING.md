# Contributing to Eye Detector

Thank you for your interest in contributing! This document provides guidelines for contributing to the project.

## Code of Conduct

By participating in this project, you agree to abide by our [Code of Conduct](CODE_OF_CONDUCT.md).

## How to Contribute

### Reporting Bugs

1. Check if the bug has already been reported in [Issues](https://github.com/yourusername/eye-detector/issues)
2. If not, create a new issue with:
   - Clear, descriptive title
   - Steps to reproduce
   - Expected vs actual behavior
   - Screenshots (if applicable)
   - Environment details (OS, Python version, hardware)

### Suggesting Features

1. Open an issue with the "enhancement" label
2. Describe the feature and its use case
3. Explain why it would be valuable

### Pull Requests

1. Fork the repository
2. Create a feature branch: `git checkout -b feature/your-feature-name`
3. Make your changes
4. Run tests: `python -m pytest tests/ -v`
5. Run linters: `black . && ruff check .`
6. Commit with clear messages: `git commit -m "Add feature: description"`
7. Push to your fork: `git push origin feature/your-feature-name`
8. Open a Pull Request

## Development Setup

```bash
# Clone your fork
git clone https://github.com/yourusername/eye-detector.git
cd eye-detector

# Create virtual environment
python3 -m venv venv
source venv/bin/activate

# Install development dependencies
pip install -e ".[dev]"

# Download model
python download_model.py

# Run tests
python -m pytest tests/ -v
```

## Code Style

### Python Style Guide

- Follow [PEP 8](https://pep8.org/) with some modifications
- Use [Black](https://black.readthedocs.io/) for formatting (line length: 100)
- Use [Ruff](https://docs.astral.sh/ruff/) for linting
- Type hints encouraged but not required

### Running Formatters/Linters

```bash
# Format code
black .

# Check linting
ruff check .

# Type checking (optional)
mypy .
```

### Commit Messages

Follow [Conventional Commits](https://www.conventionalcommits.org/):

```
type(scope): description

[optional body]

[optional footer]
```

Types: `feat`, `fix`, `docs`, `style`, `refactor`, `test`, `chore`, `perf`

Examples:
```
feat(detector): add support for multiple face detection
fix(ui): resolve calibration progress bar not updating
docs(readme): update installation instructions
test(metrics): add test for EAR calculation edge cases
```

## Testing

### Unit Tests

```bash
# Run all tests
python -m pytest tests/ -v

# Run with coverage
python -m pytest tests/ --cov=. --cov-report=html

# Run specific test file
python -m pytest tests/test_eye_metrics.py -v
```

### Integration Testing

Test with actual webcam:
```bash
python main.py --cli --show
```

### Test Guidelines

- Write tests for new functionality
- Keep tests fast and isolated
- Use mocks for external dependencies
- Test edge cases and error conditions

## Architecture Guidelines

### Adding New Features

1. **Core logic** → Add to appropriate module (`eye_metrics.py`, `calibration.py`, `detector.py`)
2. **Configuration** → Add to `config.py` with proper defaults
3. **UI** → Add to `ui.py` following existing patterns
4. **Tests** → Add corresponding tests in `tests/`

### Module Responsibilities

| Module | Responsibility |
|--------|----------------|
| `config.py` | Configuration management, persistence |
| `eye_metrics.py` | EAR calculation, classification, blink detection |
| `calibration.py` | Adaptive threshold calibration |
| `detector.py` | MediaPipe integration, frame processing |
| `ui.py` | PySide6 GUI, user interaction |
| `main.py` | Entry point, CLI/GUI dispatch |

## Performance Considerations

- Keep CPU usage low for laptop compatibility
- Avoid blocking the UI thread
- Use efficient NumPy operations
- Profile before optimizing

## Documentation

- Update README.md for user-facing changes
- Add docstrings for new public functions/classes
- Update type hints
- Comment complex algorithms

## Release Process

1. Update version in `pyproject.toml`
2. Update CHANGELOG.md
3. Create release tag: `git tag v1.0.0`
4. Push tag: `git push origin v1.0.0`
5. GitHub Actions will build and publish (if configured)

## Questions?

- Open an issue for discussion
- Check existing issues/PRs for context
- Be respectful and constructive

Thank you for contributing! 🎉