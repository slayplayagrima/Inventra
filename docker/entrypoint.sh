#!/bin/sh
# Apply database migrations, then serve the API on $PORT. No data is seeded: the instance
# starts empty and data is imported through the API.
set -eu
exec inventra-api
