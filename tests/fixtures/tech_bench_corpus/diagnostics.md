# Runtime Diagnostics

## Error E-4088
Error E-4088 occurs when TLS handshake negotiation fails against an expired intermediate certificate.
Resolution: rotate the certificate bundle and restart the ingress proxy.

## Release v3.12
Runtime release v3.12 enables strict manifest checksum verification on startup.

## Health Endpoint
Call api/v2/health to verify worker queue readiness before routing live traffic.
