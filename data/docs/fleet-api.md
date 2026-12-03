# Fleet Manager REST API

Base URL: `https://api.northwind.example/v2`

## Authentication

All requests require an API token in the `Authorization: Bearer <token>` header. Tokens are created
in Fleet Manager under Settings > API Tokens and expire after 90 days. Tokens can be scoped to
`read`, `tasks:write` or `admin`.

## Rate limits

The API allows 600 requests per minute per token. Exceeding the limit returns HTTP 429 with a
`Retry-After` header. Webhook deliveries do not count against the rate limit.

## Creating a task

`POST /sites/{site_id}/tasks` creates a transport task. Required fields: `pickup_location`,
`dropoff_location` and `priority` (1-5, where 1 is the most urgent). Optional: `robot_type`
(`atlas` or `sparrow`) and `deadline` (ISO 8601). The response includes the task `id` and an
`estimated_completion` timestamp.

## Webhooks

Register a webhook with `POST /webhooks`. Events include `task.completed`, `task.failed`,
`robot.battery_low` (sent below 15% charge) and `robot.error`. Webhook payloads are signed with
HMAC-SHA256 in the `X-Northwind-Signature` header; failed deliveries are retried 5 times with
exponential backoff.
