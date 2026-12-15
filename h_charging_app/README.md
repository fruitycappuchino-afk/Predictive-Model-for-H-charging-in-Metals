# Hydrogen Charging Predictor App

## Code Files

| File | Description |
|---|---|
| `app.py` | Streamlit interface: collects material, charging, sample and microstructure inputs and displays the results. |
| `H_charging_predict.py` | Core solver: trap site densities, Oriani equilibrium trapping, power-law charging relation and 1-D diffusion for charging time. |
| `app_parameters.py` | Connects the parameter file to the solver, handling unit conversion, volume traps and default values. |
| `parameter_schema.py` | Converts the reference parameter JSON into the format the solver expects, without changing the file. |
| `hydrogen_trap_parameters.json` | Trap energies, trap densities, diffusivities, charging constants and source notes for each material. |
| `microstructure_bridge.py` | Runs grain or cell size measurement on an uploaded micrograph. |
| `tem_bridge.py` | Runs TEM precipitate analysis and converts the output into model inputs. |
| `manual_precipitates.py` | Validates manually entered precipitate data and converts counts or volume fractions into model inputs. |
| `check_defaults.py` | Checks the default cases against independent hand calculations and stored measurements. |
| `test_parameter_import.py` | Tests the connection between the parameter file and the solver. |
| `test_manual_precipitates.py` | Tests manual precipitate input handling. |
| `test_microstructure_bridge.py` | Tests scale calibration and size measurement on synthetic images. |
| `requirements.txt` | Python dependencies. |