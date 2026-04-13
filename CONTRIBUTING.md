# Contributing to StateBridge

Thank you for your interest in contributing to StateBridge!

## Getting Started

1. Fork the repository on GitHub
2. Clone your fork: `git clone https://github.com/YOUR_USERNAME/StateBridge.git`
3. Create a virtual environment and install dependencies: `make install-dev`
4. Create a new branch for your changes

## Development Workflow

### Code Style

We use `black` for formatting and `ruff` for linting:

```bash
# Format code
make format

# Check linting
make lint
```

### Running Tests

```bash
make test
```

### Smoke Test

Verify your changes don't break the pipeline:

```bash
make smoke
```

## Pull Requests

- Keep PRs focused and concise
- Include a clear description of the changes
- Add tests for new functionality
- Ensure all tests pass before requesting review

## Reporting Issues

- Use the GitHub Issues tab
- Provide a clear description and reproduction steps
- Include relevant logs or error messages

## License

By contributing, you agree that your contributions will be licensed under the Apache 2.0 License.
