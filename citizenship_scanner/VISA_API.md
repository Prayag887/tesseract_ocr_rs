# Visa scanning API

The visa scanner uses the citizenship service’s existing OCR models. It selects the visa with the latest readable issue date when multiple visas are detected. Behind the gateway its routes are:

1. `POST /visa/scan`, multipart form field `image`: upload an image and receive an `id` and crop corners.
2. Optional: `POST /visa/crop/{id}`, JSON body `{"corners":[[x,y],[x,y],[x,y],[x,y]]}`: select one visa in original-image pixels, ordered top-left, top-right, bottom-right, bottom-left. Include its QR code.
3. `POST /visa/extract/{id}`: read the original image, or the selected crop if one was applied. This returns the raw `qr_data`, parsed `qr_fields`, merged visa fields, and warnings. Each nonempty QR value takes precedence; a configured lookup fills further fields, and OCR supplies missing values. Dates are returned in their source format. Null means not read. Both compact `v=country,visa,passport,dob` and named query parameters are supported, matching the Android app. QR and OCR identifier disagreements are reported in warnings. QR content alone is untrusted and does not establish authenticity.

When multiple visas are detected, the newest valid issue date is selected; unreadable or tied issue dates return HTTP 400 so a caller can crop one visa. Multiple QR codes in the selected region also return HTTP 400. Detection is not guaranteed: review all fields and the selected visa against the original. An unreadable QR is reported in `warnings`. The scan is kept in memory to allow crop corrections; as with other scan sessions, abandoned sessions live until service restart.

To retrieve additional details, set `VISA_LOOKUP_URL` to the trusted HTTPS verification endpoint (the Android project uses its own `/api/visa-check/` backend) and optionally set `VISA_LOOKUP_TOKEN` to a bearer token. The service sends the QR country, visa number, passport number, and date of birth to that endpoint. The endpoint must return a `visa_detail` JSON object with matching visa and passport numbers. Requests time out after five seconds and redirects are disabled. A failed, unconfigured, or mismatched lookup falls back to QR and OCR with a warning. The service never requests the URL encoded in an uploaded QR image. Configure these environment variables for Docker Compose as needed.

When connecting directly to the citizenship service, the paths are the same. The gateway must route `/visa/` to that service. Existing deployments using a separate reverse proxy need the same route added there.
