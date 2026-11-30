
This project will investigate finance markets relationships, dependencies, 
and correlations using main 2 approaches: complex network analysis and machine learning techniques.
The goal is to provide insights into market trends, inform investment strategies, evaluate risks
and maybe even predict market future direction.

Preliminary Steps:
connect to a financial data source and retrieve historical metrics.
Ingest the data into a suitable format for analysis (raw price -> normalized returns).

Complex Networks:
build a financial network based on correlations between assets.
analyze the network's topology, including degree distribution, clustering coefficient, and path lengths.
calculate centrality measures (degree, betweenness, closeness) to identify influential assets.
detect communities within the network using algorithms like Louvain or Girvan-Newman.
detect risk contagion patterns by simulating shocks to the network and observing how they propagate.

Advanced Machine Learning:
apply Graph Neural Networks (GNNs) to the financial network to predict future returns or risks.
Apply techniques like Graph Convolutional Networks (GCNs) or Graph Attention Networks (GATs) 
to leverage the graph structure for improved predictions.
Apply knowledge from previous complex network analysis to inform the design of the GNN models, 
such as incorporating centrality measures or community structures as features.
compare the performance of GNN models with traditional machine learning models (e.g., Random Forest, XGBoost)
compare different methods - using complex network analysis, using macroeconomic indicators
- to evaluate their predictive power and robustness.

I tested different groups of assets during development. The current code excludes USDT, USDC, and POL. The main Phase A results in the report use all 16 coins.
