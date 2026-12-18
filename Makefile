PYTHON ?= python3
CXX ?= g++
CXXFLAGS ?= -O3 -fno-math-errno
export OPENBLAS_NUM_THREADS := 1

TARGET := src/libexact_prop_cpu.so
FAST := src/libexact_prop_1b_cpu.so
TEMPLATES := results/earth_model_3d_templates.npz

.PHONY: all verify templates smoke smoke-fast facilities scan scan-reference roadmap reproduce validate figures clean
.NOTPARALLEL:

all: $(TARGET) $(FAST)

$(FAST): src/exact_prop_1b_cpu.cpp
	$(CXX) $(CXXFLAGS) -fopenmp -shared -fPIC $< -o $@

$(TARGET): src/exact_propagator_cpu.cpp
	$(CXX) $(CXXFLAGS) -fopenmp -shared -fPIC $< -o $@

verify:
	$(PYTHON) src/check_inputs.py

templates: verify $(TEMPLATES)

$(TEMPLATES): src/earth_model_3d.py data/earth_models/SEMUCB-WM1_dvs.nc data/earth_models/S40RTS_dvs.nc
	$(PYTHON) src/earth_model_3d.py

smoke: templates $(TARGET)
	$(PYTHON) src/scan180.py --check

facilities: templates
	$(PYTHON) src/facilities.py

smoke-fast: templates $(FAST)
	$(PYTHON) src/scan_1b.py --bench

scan: templates $(FAST)
	$(PYTHON) src/scan_1b.py

scan-reference: templates $(TARGET)
	$(PYTHON) src/scan180.py

roadmap: templates
	$(PYTHON) src/roadmap.py

reproduce: facilities scan roadmap

validate: templates
	$(PYTHON) src/check_cc.py
	$(PYTHON) src/check_response.py
	$(PYTHON) src/check_response.py --cid

figures: templates
	$(PYTHON) src/plot_fig1_earth_model.py
	$(PYTHON) src/plot_fig2_3_4_prl.py
	$(PYTHON) src/plot_figS1_3d_volume.py

clean:
	rm -f $(TARGET) $(FAST)
