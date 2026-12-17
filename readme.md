## Cost-Adapted AgentRouter

**Note**: This code has been modified from `https://anonymous.4open.science/r/AgentRouter/` from the AgentRouter paper found here `https://arxiv.org/abs/2510.05445`.

### Presentation Link
The project presentation can be found [here.](https://docs.google.com/presentation/d/1oJrhzPTHlt3rEkmTdzTzcwDw816FL54i7eC7MfN7AKA/edit?usp=sharing)

## Installation

1. Run `pixi install` for Python dependencies.
2. Setup model serving service of choice (e.g. llama.cpp) with desired models.
3. Edit `models.ini` with desired model configuration.
4. Run `1_get_data_run.bash` to download the `2wiki` dataset and build its graphs.
5. Run `2_enrich_data_run.bash` to add question type features to the graphs.
6. Run `3_train_run.bash` to train the model and run evaluation. This will run the model for `lambda=0, 0.1, 0.15, 0.2, 0.3, 0.5, 0.7`.

## Methedology and Results to be added.
