## Cost-Adapted AgentRouter

**Note**: This code has been modified from `https://anonymous.4open.science/r/AgentRouter/` from the AgentRouter paper found here `https://arxiv.org/abs/2510.05445`.

### Presentation Link
The project presentation can be found [here.](https://docs.google.com/presentation/d/1oJrhzPTHlt3rEkmTdzTzcwDw816FL54i7eC7MfN7AKA/edit?usp=sharing)

### Installation / Usage

1. Run `pixi install` for Python dependencies.
2. Setup model serving service of choice (e.g. llama.cpp) with desired models.
3. Edit `models.ini` with desired model configuration.
4. Run `1_get_data_run.bash` to download the `2wiki` dataset and build its graphs.
5. Run `2_enrich_data_run.bash` to add question type features to the graphs.
6. Run `3_train_run.bash` to train the model and run evaluation. This will run the model for `lambda=0, 0.1, 0.15, 0.2, 0.3, 0.5, 0.7`.

Note: Once the `runs/*/agent_answers_cache.jsonl` has been generated once, retraining can be done significantly quicker as all LLM outputs do not require re-running.

### Introduction
Large language models (LLMs) are often used for question-answering tasks. However, choosing the best LLM is not necessarily clear due to the variety of options with differing trade-offs. Some options that impact choice include (1) parameter-size, with higher parameter models performing better while also being more expensive, (2) training data which can impact how well the model performs at different tasks, and (3) modality which determines what inputs the model can operate on. Beyond the models themselves, how the model is utilized via prompting strategies can greatly impact both the performance and cost. Thus, there has been much work done on ways of routing to the best model based on different metrics.

One recent example is Agent Router which represents questions, their context, and agents in graph-form as seen in figure 1. A graph neural network (GNN) is then trained on annotated question-answering datasets to predict a probability distribution on the edges connecting agents to the query where the top-k agents with the highest probability of answering the question well are selected and run.


<img src="figures/graph_example.png" width="320"> 

Figure 1: Example graph showcasing how questions, their context, and agents are represented as nodes within the graph neural network.

Agent Router optimizes the best route solely based on the F1 score. While this helps it predict the response with the highest quality, it fails to account for scenarios where no difference between cheaper and more expensive model response exists. The next section works through how the implementation was adapted for this use case, whether the lack of cost optimization does hurt the model, as well as how the implementation is updated to include a cost objective. 

### Methodology
#### Preliminary changes to the implementation
Agent Router originally utilizes the service Together AI for its calls to LLMs, however, in order to make the code more reproducible in a local-only setting, the implementation has been modified to make calls via the OpenAI API endpoints. This has been combined with llama-cpp's model routing config file to allow for quick serving and use of local models. 

Some of the models the original paper deployed have been changed as well. Mixtral-8x7B was swapped for Gemma-4-E4B due to resource constraints as well as Gemma-4-E4B being a solid low-parameter model. Llama3-8B-lite was switched in favor of Qwen3.5-9B as the original model is outdated now compared to Qwen3.5-9B. Qwen2.5-7b was kept as the only model with no internal-reasoning while GPT-OSS-20B was kept for its mixture-of-experts architecture.

One area that required reduction was the number of prompting strategies. The original paper implemented eight strategies, but due to resource constraints, this implementation reduces it to two, raw output and chain-of-thought reasoning. Raw output represents a cheaper but lower quality strategy while the other represents a more expensive yet higher quality strategy.  

#### Whether cost optimization is necessary
To first ensure optimizing cost was a necessary modification, we analyzed whether agents can share the same response on the same questions. This was done by running all eight agents on 100 questions. For each question, the proportion of agents producing the same answer was computed. It was found that on average about 36% of models produce the same answer per question and that for 25% of the questions, at least half the models shared the same response. Figure 2 is a more detailed representation of how many questions have models performing equally in terms of quality.

<img src="figures/response_sim.png" width="800"> 

Figure 2: Figure tracks what proportion of agent responses matched across questions.

The redundancy in agent response supports incorporating cost metrics in our optimization in order to not only predict the best response but also the cheapest one possible.

#### Cost objective implementation
To update the objective function, first the cost needed to be tracked. The token usage of each model was chosen as it represents a universal way across models to capture the generation length. Thus, the total token usage, including internal reasoning tokens when applicable, is tracked per question per agent.

With that complete, the `token_cost` of agent `a` for query `q` is defined as the following:

$$
\text{token\\_cost}(a, q) = \frac{t(a, q) - \min_{b \in A} t(b, q)}{\max_{b \in A} t(b, q) - \min_{b \in A} t(b, q)}
$$

Where `t(a,q)` is the total token usage of agent `a` for query `q` and `A` is the set of all agents. The `token_cost` is min-max normalized in order to remove bias from question and prompt lengths. This also results in the `token_cost` being between 0 and 1. The complete score is then defined as:

$$
s(a, q) = \text{F1}(a, q) - \lambda \ \text{token\\_cost}(a, q)
$$

Where $\lambda$ is a hyper-parameter between 0 and 1 that represents how much the token cost should be weighed. Here $\lambda = 0$ results in not training for the token cost at all where as $\lambda = 1$ results in prioritizing token cheapness as much as possible.

Finally to measure how $\lambda$ impacts both F1 score and token usage, the router was trained on $\lambda = 0.0, 0.1, 0.15, 0.2, 0.3, 0.5, 0.7$
and the test results for the F1 score and token usage were plotted.

### Results
The results shown in figures 3 and 4 demonstrate the quality and cost of responses varies among agents.

<img src="figures/f1_box.png" width="800"> 
Figure 3: Bar plot comparing the average F1 score across agents of different models and prompting strategies.

<img src="figures/token_usage.png" width="800"> 
Figure 4: Box plot comparing the token usage distribution of agents of different models and prompting strategies. 

The impact of $\lambda$ on F1 score and token usage can be seen in figure 5. Going from $\lambda = 0.0$ to $\lambda = 0.1$ cuts the token usage by around 9% while reducing F1 score by less than 2%. Meanwhile, going from $\lambda = 0.0$ to $\lambda = 0.15$ cuts the token usage by significantly more (around 22%) however it reduces the F1 score by around 8%. Beyond that the F1 score drops rapidly.  

<img src="figures/lambda_tradeoff.png" width="800"> 
Figure 5: Scatter plot comparing token usage versus F1 scores of trained routers across different values of $\lambda$.


### Conclusion
Although the original Agent Router successfully routed from a set of agents for optimal quality performance, different agents were shown to produce equally-valuable responses. This motivated the additional of a cost metric to not only choose the best performing model but the least costly one too. This cost-modified version of Agent Router was shown, with the right $\lambda$ hyper-parameter, to be able to route to cheaper agents while maintaining performance. The choice of the value of $\lambda$ itself depends on how acceptable degradation in performance is relative to token consumption reduction.

Overall, there are several ways this approach can still be potentially improved. Firstly, hyper-parameters like `\lambda` can be incorporated into the graph representation as meta nodes where the router could predict what value results in the best responses based on the training data. Another potential improvement comes in extending this router to multimodal datasets. Since the nodes are already being represented as embeddings within the graph, this can be similarly achieved by using multimodal embedding models such as Google's embeddinggemma-2. Finally, other learning techniques such as semi-supervised or unsupervised learning should be explored to reduce the burden of training on human-annotated datasets.

### File structure
`pixi.toml` is the environment file with the necessary packages.

`readme.md` contains instructions for use as well as the final report.

`figures` contains the figures used in the report.

`plot_scripts` are scripts used to generate figures.

`runs` contains the cached `\lambda` runs to speed up testing.

`data` is where the dataset is downloaded and the graph is built.

`graph_build` contains the utilities for building the graph.

`agentrouter_train` contains the utilities for training the router.

`scripts` contains the runner scripts that run the graph building and agent training.`

`*.bash` files are saved commands to run the different stages of the pipeline.

### References

Zhang, Z., Shi, K., Yuan, Z., Wang, Z., Ma, T., Murugesan, K., Galassi, V., Zhang, C., & Ye, Y. (2025). AgentRouter: A knowledge-graph-guided LLM router for collaborative multi-agent question answering. https://arxiv.org/abs/2510.05445
