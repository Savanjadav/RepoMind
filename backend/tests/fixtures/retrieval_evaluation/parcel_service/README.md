# Parcel Service

A fictional parcel quotation service. Prices are integer cents; no payment or network calls occur.

## Architecture

The service validates quantities and prices before calculating a quote. Validation and totals live in separate modules.

## Background jobs

A delivery job is retried only while its attempt count is below the configured maximum. RetryPolicy defaults to three attempts.
