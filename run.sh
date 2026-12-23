#!/bin/bash

case "$1" in
	r)
		shift
		exec python3 -m sttweb "$@"
		;;
	t)
		shift
		pytest "$@"
		;;
	d)
		shift
		exec docker compose up -d --build "$@"
		;;
	*)
		echo "usage: run.sh [r|t|d] [args]"
		echo "  r [args]  run the web server locally (args passed to sttweb, e.g. --port 9000)"
		echo "  t [args]  run the test suite"
		echo "  d          build & start the docker compose stack"
		;;
esac