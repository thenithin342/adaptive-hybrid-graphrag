# Error Code Reference

## Error E-1047
Error E-1047 occurs when the configuration cache checksum fails validation after a partial firmware update.
Resolution: clear the local cache directory, verify the signed manifest, and restart the telemetry service.

## Error E-2091
Error E-2091 indicates a transient timeout while synchronizing optional audit logs over a degraded network link.
Resolution: retry after 60 seconds or switch to offline spooling mode.
