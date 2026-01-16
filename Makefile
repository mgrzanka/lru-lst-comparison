PROJECT_NAME = ZPRP_25Z_LRU
PYTHON_VERSION = 3.10
PYTHON_INTERPRETER = python

.PHONY: requirements
requirements:
	$(PYTHON_INTERPRETER) -m pip install -U pip
	$(PYTHON_INTERPRETER) -m pip install -r requirements.txt

.PHONY: clean
clean:
	find . -type f -name "*.py[co]" -delete
	find . -type d -name "__pycache__" -delete

.PHONY: lint
lint:
	flake8 lru_comparison
	isort --check --diff lru_comparison
	black --check lru_comparison

.PHONY: format
format:
	isort src
	black src

.PHONY: create_environment
create_environment:
	@bash -c "if [ ! -z `which virtualenvwrapper.sh` ]; then source `which virtualenvwrapper.sh`; mkvirtualenv $(PROJECT_NAME) --python=$(PYTHON_INTERPRETER); else mkvirtualenv.bat $(PROJECT_NAME) --python=$(PYTHON_INTERPRETER); fi"
	@echo ">>> New virtualenv created. Activate with:\nworkon $(PROJECT_NAME)"

.PHONY: run_exp2
run_exp2:
	$(PYTHON_INTERPRETER) -m src.experiments.exp2_noise_free_and_noisy_sequences.run_experiment

.PHONY: run_exp3
run_exp3:
	$(PYTHON_INTERPRETER) -m src.experiments.exp3_noise_and_singla_on_same_chanel.run_experiment

.PHONY: run_exp6
run_exp6:
	$(PYTHON_INTERPRETER) -m src.experiments.exp6_temporal_order.run_experiment

.PHONY: notebook
notebook:
	$(PYTHON_INTERPRETER) -m jupyter notebook notebooks/
