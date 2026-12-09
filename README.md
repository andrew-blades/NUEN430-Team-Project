# NUEN430-Team-Project
Modeling the negative temperature reactivity feedback of U-ZrH fuel with finite volume time-stepping.

## TO RUN
Run [main.py](src/main.py#L496-L503) to have our solver find a steady state solution and begin a transient solver after a step reactivity change. It will then plots some figures showing the results.

## Practices
Any constants used should be written to a YAML file and imported at runtime.
This will prevent constant value mismatches and keep things organized.

## Dependencies
See [requirements.txt] for full list of dependencies, or run:

```pip install -r requirements.txt```

To automatically download all required dependencies.

When a new package is installed and used in this repository, make sure to run

```pip freeze > requirements.txt```

and make a note in the commit that a new dependency has been added.

## Plots and their locations
| Plot code | Plot |
| --- | --- |
| [Transient_plots.py](src/Transient_plots.py#L75-L92) | ![LinearPowerAndTemperatureOT](src/output/saved/LinearPowerAndTemperatureOT.svg) |
| [coupled_eigensolver.py](src/coupled_eigensolver.py#L254-L266) | ![HeatMapN200](src/output/saved/HeatMapN200.png) |
| [coupled_eigensolver.py](src/coupled_eigensolver.py#L254-L266) | ![HeatMapN100](src/output/saved/HeatMapN100.png) |
| [coupled_eigensolver.py](src/coupled_eigensolver.py#L269-L283) | ![Eigenvalue_Picard_History](src/output/saved/Eigenvalue_Picard_History.png) |
| [SPI_convergence.py](src/SPI_convergence.py#L71-L93) | ![Eigensolver_convergence](src/output/saved/Eigensolver_convergence.svg) |
| [time_solver.py](src/time_solver.py#L478-L493) | ![decaying_transient_stability_study_0.0047](src/output/saved/decaying_transient_stability_study_0.0047.png) |
| [coupled_eigensolver.py](src/coupled_eigensolver.py#L269-L283) | ![coupled_convergence](src/output/saved/coupled_convergence.svg) |
| [HT_solver_convergence.py](src/HT_solver_convergence.py#L224-L278) | ![uniform_convergence](src/output/saved/uniform_convergence.png) |
| [time_solver.py](src/time_solver.py#L458-L476) | ![transient_stability_study_0.1](src/output/saved/transient_stability_study_0.1.png) |
| [time_solver.py](src/time_solver.py#L458-L476) | ![transient_stability_study_0.0047](src/output/saved/transient_stability_study_0.0047.png) |
| [time_solver.py](src/time_solver.py#L401-L455) | ![transient_convergence_study](src/output/saved/transient_convergence_study.svg) |
| [time_solver.py](src/time_solver.py#L401-L455) | ![temporal_convergence](src/output/saved/temporal_convergence.png) |
| [HT_solver_convergence.py](src/HT_solver_convergence.py#L224-L278) | ![square_convergence](src/output/saved/square_convergence.png) |
| [HT_solver_convergence.py](src/HT_solver_convergence.py#L224-L278) | ![rod_convergence](src/output/saved/rod_convergence.png) |
| [time_solver.py](src/time_solver.py#L387-L399) | ![null_transient](src/output/saved/null_transient.svg) |
| [coupled_eigensolver.py](src/coupled_eigensolver.py#L254-L266) | ![n800](src/output/saved/n800.png) |
| [Transient_plots.py](src/Transient_plots.py#L75-L92) | ![LinearPowerAndTemperaturePromptJump](src/output/saved/LinearPowerAndTemperaturePromptJump.svg) |
