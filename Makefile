.PHONY: run-pre run-post run-post-fast check

run-pre:
	python src/inflation_nowcasting.py --preset pre_covid

run-post:
	python src/inflation_nowcasting.py --preset post_covid

run-post-fast:
	python src/inflation_nowcasting.py --preset post_covid --no_rolling --estimators OLS,RidgeCV

check:
	python -m py_compile src/inflation_nowcasting.py
