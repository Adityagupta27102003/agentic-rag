# Fleet Manager Incident Runbook

## Severity levels

- **SEV1**: Fleet Manager is down for a whole site or robots have stopped moving. Page the on-call
  engineer immediately; the incident commander must post an update in #incidents every 30 minutes.
- **SEV2**: Degraded performance (task assignment latency above 5 seconds) or one feature unavailable.
  Updates every 2 hours.
- **SEV3**: Minor bugs with a workaround. Handled in normal business hours.

Customer-facing status page updates are required for SEV1 and SEV2 within 15 minutes of declaring.

## Robot stuck in "localization lost" state

1. Check the robot's lidar health in Fleet Manager under Diagnostics > Sensors.
2. If lidar health is OK, command the robot to "relocalize" from its last known position.
3. If relocalization fails twice, dispatch a technician to drive the robot manually to the nearest
   charging dock, which acts as a known reference point.
4. File a ticket with the robot's serial number and the map version.

## Task assignment latency is high

Most latency incidents are caused by the route-planning service running out of memory. Check the
`route-planner` pods; if memory usage is above 90%, scale the deployment to at least 6 replicas
and restart the oldest pods. Long-term fixes are tracked by the platform team.

## Post-incident review

Every SEV1 and SEV2 needs a blameless post-incident review document within 5 business days,
including a timeline, root cause, and at least one follow-up action with an owner.
