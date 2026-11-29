# Security and Operational Limitations

Author: Tariq Hussain

## Implemented Controls

- Non-root container runtime.
- CPU-only inference.
- Offline local model loading.
- Loopback-only published API port.
- Container memory limit of 3 GiB.
- Request schema validation.
- Synthetic rather than real customer data.
- Git ignore rules for common secret files.
- Git LFS for the large sentiment model.
- SHA-256 integrity verification.

## Deployment Boundaries

This educational API does not implement authentication,
TLS termination, distributed rate limiting or production
monitoring.

Do not expose it directly to the public internet.

Batch items do not have the same individual length
constraints as the single-ticket request schema.

Serialized joblib and training artifacts must be loaded
only from trusted sources.

The dependency versions reproduce the lab environment.
A complete vulnerability assessment has not been performed.

## Cleanup Policy

Complete validation and remote repository verification
before removing lab-specific runtime resources.

Preserve source code, datasets, trained models, reports,
graphics and Git history.
