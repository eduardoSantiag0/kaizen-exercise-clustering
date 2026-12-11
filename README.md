## Agrupamento automático de exercícios de Go utilizando aprendizado de máquina não supervisionado

**Problema**

O Kaizen Companion possui um conjunto de exercícios gerados a partir de partidas históricas e analisados pelo KataGo. Entretanto, esses exercícios não possuem uma categorização que permita identificar quais posições exigem raciocínios semelhantes. A classificação manual é trabalhosa, subjetiva e pouco escalável.

**Objetivo**

Identificar automaticamente famílias de exercícios semelhantes a partir das características do tabuleiro e das possíveis continuações, sem depender de rotulação manual.

1. A metodologia consiste na extração de atributos relacionados à 
    1. configuração do tabuleiro
    2. à distribuição das pedras
    3. às liberdades dos grupos (incluindo a liberdade mínima entre grupos no raio local da jogada, não só o grupo mais próximo)
    4. às características das possíveis continuações 
2. Seguida da aplicação e comparação dos algoritmos K-Means, Mapas Auto-Organizáveis de Kohonen (SOM) e Fuzzy C-Means (para quantificar quão difusos/sobrepostos os clusters realmente são, além do que uma projeção 2D como t-SNE sugere visualmente).
3. O objetivo é avaliar a capacidade desses algoritmos de identificar famílias de exercícios potencialmente relevantes para o aprendizado, sem a necessidade de classificação manual. 
4. A validação dos agrupamentos combina índices internos (silhouette, Davies-Bouldin, Calinski-Harabasz), testes de significância e tamanho de efeito por atributo (Kruskal-Wallis + epsilon²), associação com `phase`/`winrateDrop` (qui-quadrado + V de Cramér), estabilidade entre múltiplas seeds (Adjusted Rand Index) **e inspeção manual de exemplos reais** - protótipos e casos marginais de cada cluster, com o tabuleiro reconstruído a partir do SGF original e, quando necessário, visualizados no Sabaki junto com os ramos de candidatos do KataGo (`make_variation_sgf.py`). Essa inspeção já corrigiu duas vezes a leitura puramente estatística de um cluster (ver "Resultado atual" abaixo).
- Futuramente: utilizar os agrupamentos como base para um sistema de treinamento adaptativo, empregando Bayesian Knowledge Tracing para estimar o domínio individual de cada família de exercícios e algoritmos genéticos para otimizar a composição das sessões de estudo de acordo com as dificuldades de cada jogador.

**Atributos**

24 atributos numéricos por ponto crítico, em 4 categorias (ver `extract_features.py` para a definição exata de cada um); 23 entram no treinamento (`edge_distance` ficou com efeito ~0 de significância por cluster e foi tirado do conjunto `"all"` usado no notebook, mas continua disponível pra comparação):
- **Estruturais** (candidatos considerados pelo KataGo): `candidate_count`, `mean_depth`, `max_depth`, `depth_std`
- **Decisórios** (o quão afiada/calculada é a escolha): `visit_entropy`, `utility_gap`, `prior_visit_gap`
- **Espaciais** (onde no tabuleiro as variações jogam): `spatial_dispersion`, `mean_move_distance`, `pv_overlap`
- **Posicionais/grupos** (estado real do tabuleiro, replayado com capturas a partir do SGF): `own_stone_density`, `opponent_stone_density`, `nearest_own_stone`, `nearest_opponent_stone`, `edge_distance`, `nearest_own_group_liberties`, `nearest_own_group_size`, `nearest_opponent_group_liberties`, `nearest_opponent_group_size`, `local_group_count`, `weakest_own_group_distance`, `weakest_opponent_group_distance`, `local_own_group_min_liberties`, `local_opponent_group_min_liberties`

`correlationId`, `criticalPointIndex`, `move`, `phase` e `winrateDrop` são metadados de identificação/inspeção - não entram no treinamento dos modelos.


**Resultado atual (K-Means, K=4)**

| Cluster | % | winrateDrop médio | Perfil |
|---|---|---|---|
| Tactical Reading | 37,9% | 20,1 p.p. | candidatos sérios com profundidade parecida entre si + cauda de candidatos descartados rápido (ver nota sobre orçamento de busca acima) |
| Empty-Area Extremes | 4,7% | 12,8 p.p. | **ressalva**: mistura dois perfis ao longo de um gradiente de isolamento - 31% isolamento real dos dois lados (fuseki/área vazia), 69% (maioria) só o lado próprio sem grupo formado, com oponente adjacente (defesa de território, não invasão) |
| Alternative Evaluation | 27,3% | 7,7 p.p. (mediana ~0) | várias alternativas competitivas e intercambiáveis, sem uma resposta claramente melhor |
| Critical Move Recognition | 30,1% | 40,0 p.p. (63,3% >30 p.p.) | muitos candidatos, mas a busca converge numa alternativa específica - maior custo de erro do grupo |

A heterogeneidade do "Empty-Area Extremes" foi achada na inspeção manual (Sabaki) e confirmada na população inteira do cluster. Testamos separá-lo em dois clusters por uma regra explícita, mas o resultado ficou pior como entrega (métricas internas com sinal misto, leitura mais complicada sem ganho claro) - decisão foi manter K=4 e documentar a ressalva no notebook (`CLUSTER_NARRATIVES`, Parte C) em vez de forçar o split.

