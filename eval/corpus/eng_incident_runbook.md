# Engineering Production Incident Runbook

## Severity-1 (SEV-1) SLA
Severity-1 (SEV-1) production outages require initial incident commander acknowledgement within 15 minutes and continuous stakeholder mitigation updates every 30 minutes until resolved.

## Deployment Error ERR-K8S-409
Error code ERR-K8S-409 indicates a Helm release lock conflict caused by an interrupted upgrade. Operators must inspect the release history using helm history and execute helm rollback before retrying the deployment.
