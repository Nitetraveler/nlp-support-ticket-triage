# Lab Environment and Example Deviations

Author: Tariq Hussain

## Environment
- Ubuntu 24.04.5 LTS instead of Ubuntu 22.04 LTS.
- Python 3.12.3 instead of Python 3.10.
- All original pinned NLP package versions preserved.
- Temporary 4 GB swap for resource safety.

## Task 1
The illustrative expected output omits the word "order".
The specified preprocessing algorithm correctly retains it
because it is not an English stop word.

The original preprocessing implementation and unit tests
remain unchanged. Only the additional verification
assertion was corrected.

## Docker dependency resolution recovery

The original Docker build failed because dependencies were resolved
through the PyTorch CPU index, which lacked a required build backend.

Resolution:
- Upgrade container pip to 24.3.1.
- Install PyTorch dependencies through standard PyPI.
- Install torch 2.2.2+cpu separately without dependency resolution.
- Retain the original Python 3.10 base and pinned ML libraries.
- Validate dependencies with pip check.
- Verify offline inference with container networking disabled.

Original failed build evidence is preserved.
