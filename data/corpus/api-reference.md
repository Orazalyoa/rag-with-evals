# Device API Reference

The Northwind Device API lets developers read device state and manage fleets
programmatically. The base URL is `https://api.northwind.example/v2`.

## Authentication

All requests require a bearer token in the `Authorization` header. Tokens are created
under Settings → Developer → API tokens and are shown once at creation. A token
inherits the permissions of the account that created it.

Tokens expire after 90 days by default. A token can be revoked immediately from the
same screen; revocation propagates within 60 seconds.

## Rate limits

The default limit is **600 requests per minute** per token, measured in a sliding
window. Bulk endpoints under `/v2/fleet/` have a separate limit of 60 requests per
minute.

Every response carries `X-RateLimit-Remaining` and `X-RateLimit-Reset`. When the limit
is exceeded the API returns HTTP 429 with a `Retry-After` header in seconds. Clients
should back off exponentially and must not retry more than 5 times.

## Pagination

List endpoints return at most 100 items. Use the opaque `cursor` query parameter with
the value of `next_cursor` from the previous response. Cursors are valid for 15
minutes. Offset-based pagination is not supported.

## Error format

Errors return a JSON body with `error.code`, `error.message` and `error.request_id`.
Always log `request_id`; support cannot investigate an API problem without it.

Codes in the 4xx range are client errors and should not be retried unchanged. 503 and
429 are retryable.

## Webhooks

Register a webhook endpoint to receive `device.online`, `device.offline`,
`device.firmware_updated` and `device.alert` events. Payloads are signed with
HMAC-SHA256; the signature is in the `X-Northwind-Signature` header and must be
verified against the shared secret.

Delivery is retried with exponential backoff for up to 24 hours. An endpoint that fails
for 24 hours is disabled and must be re-enabled manually.

## Versioning and deprecation

Breaking changes ship as a new major version in the path. A deprecated version is
supported for **12 months** after the successor is released, and responses from a
deprecated version include a `Sunset` header with the removal date.
