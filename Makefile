.PHONY: run docker-run

run:
	pytest -v && python -m src.main

docker-run:
	docker build -t yubi-valuate . && docker run --rm -v "$(CURDIR)/outputs:/app/outputs" yubi-valuate
