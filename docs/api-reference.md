# API Reference

Author: Tariq Hussain

Base URL: http://127.0.0.1:8080

## GET /health

Returns status, supported categories and NER pipeline components.

## POST /analyze

Request:

    {"text":"URGENT: My PowerDock shows error E-404."}

Optional query parameter:

- engine=tfidf (default)
- engine=bert

Single-ticket text length: 3 to 5,000 characters.

Response fields:

- category
- confidence
- entities
- sentiment
- priority

Entities include label, text, start and end character offsets.

## POST /analyze/batch

Request:

    {"texts":["My package is missing.","Please close my account."]}

Accepts between one and 32 strings.
Returns a results array using the default classifier.

## Priority Rules

High: urgent keywords or negative sentiment score >= 0.98.

Medium: other negative sentiment.

Low: remaining cases.

## Error Handling

Invalid single-ticket text, unsupported engine values
and empty batches return HTTP 422.

## Interactive Documentation

GET /docs

GET /openapi.json
