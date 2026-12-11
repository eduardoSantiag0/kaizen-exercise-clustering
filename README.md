## Agrupamento automático de exercícios de Go utilizando aprendizado de máquina não supervisionado

**Problema**

O Kaizen Companion possui um conjunto de exercícios gerados a partir de partidas históricas e analisados pelo KataGo. Entretanto, esses exercícios não possuem uma categorização que permita identificar quais posições exigem raciocínios semelhantes. A classificação manual é trabalhosa, subjetiva e pouco escalável.

**Objetivo**

Identificar automaticamente famílias de exercícios semelhantes a partir das características do tabuleiro e das possíveis continuações, sem depender de rotulação manual.

1. A metodologia consiste na extração de atributos relacionados à 
    1. configuração do tabuleiro
    2. à distribuição das pedras
    3. às liberdades dos grupos
    4. às características das possíveis continuações 
2. Seguida da aplicação e comparação dos algoritmos K-means e Mapas Auto-Organizáveis de Kohonen (SOM). 
3. O objetivo é avaliar a capacidade desses algoritmos de identificar famílias de exercícios potencialmente relevantes para o aprendizado, sem a necessidade de classificação manual. 
4. A validação dos agrupamentos combina índices internos (silhouette, Davies-Bouldin, Calinski-Harabasz), testes de significância e tamanho de efeito por atributo (Kruskal-Wallis + epsilon²), associação com `phase`/`winrateDrop` (qui-quadrado + V de Cramér), estabilidade entre múltiplas seeds (Adjusted Rand Index) e inspeção qualitativa de exemplos reais (protótipos e casos marginais de cada cluster, com o tabuleiro reconstruído a partir do SGF original).
- Futuramente: utilizar os agrupamentos como base para um sistema de treinamento adaptativo, empregando Bayesian Knowledge Tracing para estimar o domínio individual de cada família de exercícios e algoritmos genéticos para otimizar a composição das sessões de estudo de acordo com as dificuldades de cada jogador.

**Atributos**

22 atributos numéricos por ponto crítico, em 4 categorias (ver `extract_features.py` para a definição exata de cada um):
- **Estruturais** (candidatos considerados pelo KataGo): `candidate_count`, `mean_depth`, `max_depth`, `depth_std`
- **Decisórios** (o quão afiada/calculada é a escolha): `visit_entropy`, `utility_gap`, `prior_visit_gap`
- **Espaciais** (onde no tabuleiro as variações jogam): `spatial_dispersion`, `mean_move_distance`, `pv_overlap`
- **Posicionais/grupos** (estado real do tabuleiro, replayado com capturas a partir do SGF): `own_stone_density`, `opponent_stone_density`, `nearest_own_stone`, `nearest_opponent_stone`, `edge_distance`, `nearest_own_group_liberties`, `nearest_own_group_size`, `nearest_opponent_group_liberties`, `nearest_opponent_group_size`, `local_group_count`, `weakest_own_group_distance`, `weakest_opponent_group_distance`

`correlationId`, `criticalPointIndex`, `move`, `phase` e `winrateDrop` são metadados de identificação/inspeção - não entram no treinamento dos modelos.

**Pipeline**

1. `submit_to_runpod.py` - envia os SGFs em `exercises/` pro endpoint RunPod com KataGo e salva os pontos críticos em `results/exercise_analysis.jsonl` (único passo que custa GPU).
2. `extract_features.py` - transforma `exercise_analysis.jsonl` em `csvs/exercise_features.csv` (transformação local, sem custo, pode ser re-rodada a qualquer momento que o conjunto de atributos mude).
3. `CLUSTERING_CERTO.ipynb` - treina e valida K-Means e SOM a partir de `exercise_features.csv`, exporta `results/out_exercise_clusters.csv`.
4. `ablation/run_ablation.py` - estudo de ablação separado, comparando subconjuntos de atributos.

**Rodando localmente**

```
python -m venv .venv
./.venv/Scripts/python.exe -m pip install numpy pandas matplotlib scikit-learn minisom seaborn ipykernel jupyter
./.venv/Scripts/python.exe -m ipykernel install --user --name kaizen-clustering --display-name "Python (kaizen-clustering)"
```

Abra `CLUSTERING_CERTO.ipynb` no VSCode e selecione o kernel "Python (kaizen-clustering)". O notebook lê `csvs/exercise_features.csv` direto (sem upload manual) e salva o resultado em `results/`.