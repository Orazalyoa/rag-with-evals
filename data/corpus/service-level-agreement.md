# Service Level Agreement

This SLA applies to Northwind Cloud and the Device API for customers on a paid plan.

## Availability commitment

We commit to a monthly uptime of **99.9%** for Plus and **99.95%** for Priority.
Uptime is measured per calendar month as successful minutes divided by total minutes,
excluding scheduled maintenance announced at least 5 days in advance.

A minute counts as failed when more than 5% of requests in that minute return 5xx
errors, or when the status page records a full outage.

## Support response targets

Priority: 4 hours for critical issues, 1 business day otherwise. Plus: 1 business day
for critical issues, 3 business days otherwise. Basic: best effort, typically 5
business days. Response targets are measured from ticket creation to first human
response, not to resolution.

A critical issue means a complete loss of service or data for a production fleet.

## Service credits

If monthly uptime falls below the commitment, the customer may claim service credits:
10% of the monthly fee below the target, 25% below 99.5%, and 50% below 99.0%.

Credits must be claimed within 30 days of the end of the affected month and are applied
to a future invoice. Credits are not paid out in cash and are the sole remedy for
missed availability.

## Scheduled maintenance

Maintenance windows are Sunday 02:00–06:00 UTC. We aim for no more than one window per
month and announce it on the status page at least 5 days ahead. Emergency maintenance
for a security fix may happen with shorter notice and does not count against uptime.

## Exclusions

The SLA does not cover downtime caused by the customer's own configuration, by
third-party networks, by force majeure, or by use of beta features. Beta features are
labelled in the console and carry no availability commitment.
