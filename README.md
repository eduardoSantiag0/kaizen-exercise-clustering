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

**Por que cada cluster foi classificado assim**

K=4 (não 3, 5 ou outro valor) veio do cotovelo + silhouette em A.1, e é o único particionamento validado como estável entre seeds (Adjusted Rand Index, B.10/C.1) - por isso o K-Means é a referência usada em produção (`cluster_kmeans`), não o SOM. O SOM (Parte B) roda em paralelo sobre os mesmos dados mas sua grade só vira 3 clusters discretos depois de agrupar os neurônios por clustering hierárquico (B.3) - ele é tratado como exploratório porque essa etapa extra de redução nunca passou pelo mesmo teste de estabilidade entre seeds.

Cada perfil abaixo foi lido a partir do z-score médio dos atributos do cluster (Parte A.4) e depois confrontado com exemplos reais no Sabaki (protótipos = mais perto do centróide; marginais = silhouette mais baixo, os que o algoritmo teve mais dúvida pra encaixar - C.1/B.11). Onde a inspeção manual contradisse ou matizou a leitura puramente estatística, isso está marcado como tal; o resto é hipótese de leitura, não fato comprovado.

- **Cluster 0 - Tactical Reading / Leitura e Exploração Tática** (2244 exercícios, 37,9%). `depth_std` é a característica de maior |z| (+0,75), mas a inspeção manual revelou que isso não significa "profundidade irregular entre boas jogadas": olhando só os candidatos sérios (top-8 por visitas), as profundidades são parecidas entre si. O que `depth_std` captura é o contraste entre esse núcleo sério e uma cauda grande de candidatos que o KataGo testou uma vez e descartou na profundidade 1 - 61% de todos os candidatos do dataset têm `pv_length` exatamente 1, e a correlação visits×pv_length é 0,94 (quase determinística: sem visitas extras, a MCTS não estende a árvore). Mesmo assim `depth_std` não é redundante com `candidate_count`/`visit_entropy` (correlação de só -0,38/-0,18): é um sinal real sobre quanto o KataGo precisou filtrar alternativas fracas rápido antes de aprofundar nas boas. Hipótese: posições com um candidato claro (ou poucos candidatos sérios) e uma cauda grande de alternativas descartadas de cara.

- **Cluster 1 - Empty-Area Extremes / Extremos de Área Vazia** (277 exercícios, 4,7% - o menor e o menos confiável dos quatro). Characteristic signature é `local_own_group_min_liberties` no teto (z=+3,99 - o valor-sentinela de "sem grupo nenhum por perto"), junto com maior distância até a pedra própria e do oponente mais próximas. A leitura inicial era "jogadas em área completamente vazia", mas checar a população inteira (não só a amostra manual de 4) mostrou que só 31% (86 de 277) de fato têm os dois lados no teto; a maioria, 69% (191), tem só o lado próprio no teto com o oponente colado do outro lado - mais parecido com "defender território sem grupo formado, sob ameaça adjacente" do que com "área vazia". Testamos dividir o cluster nessa linha (ambos os lados no teto vs. só um lado); o resultado ficou pior nas métricas internas (Calinski-Harabasz piora ao penalizar o subgrupo pequeno) e mais difícil de explicar, então a decisão foi manter os dois perfis juntos em K=4 e registrar isso como ressalva, não como categoria pedagógica confirmada - por isso o potencial pedagógico deste cluster específico ainda está marcado "a confirmar" em vez de receber um nome de habilidade.

- **Cluster 2 - Alternative Evaluation / Avaliação de Alternativas** (1616 exercícios, 27,3%, menor custo médio de erro: 7,7 p.p., mediana ~0,9 p.p.). Maior `pv_overlap` do grupo (z=+1,13), mas `spatial_dispersion` fica perto da média geral - ou seja, não é um cluster espacialmente concentrado; a inspeção manual mostra candidatos que começam espalhados pelo tabuleiro, como esperado em posições de yose com vários lances de valor parecido em cantos diferentes. O `pv_overlap` alto vem de outro lugar: correlaciona +0,80 com `mean_depth` (a maior entre os 4 clusters) e -0,55 com `candidate_count` (a menor) - sequências mais longas acabam "andando" por outras partes do tabuleiro depois do lance inicial, e é aí que cruzam com as de outros candidatos. Hipótese: comparação de alternativas competitivas que começam em partes diferentes do tabuleiro mas cuja leitura se estende o bastante pra tocar áreas em comum depois - não necessariamente "técnica de yose" só porque o cluster tem bastante `endgame`. Fronteira conhecida: pelo menos um exemplo inspecionado (correlationId=235765) fica quase empatado entre os centróides 0 e 2, e o Fuzzy C-Means também discorda do K-Means ali (confiança 0,65, bem abaixo da média de 0,91 do cluster) - o limite entre esses dois clusters não é nítido nessa região.

- **Cluster 3 - Critical Move Recognition / Reconhecimento de Jogadas Críticas** (1785 exercícios, 30,1%, maior custo médio de erro do grupo: 40,0 p.p., 63,3% acima de 30 p.p.). Muitas alternativas consideradas (`candidate_count` alto, z=+1,09), mas a busca converge numa delas (`mean_depth` e `visit_entropy` menores que a média) e as variações têm pouca sobreposição espacial entre si (`pv_overlap` menor). Hipótese: posições em que reconhecer a alternativa superior é mais relevante do que explorar várias sequências longas - o cluster de maior consequência estimada por erro entre os quatro.

Nenhum desses quatro é, sozinho, uma redescoberta de `phase` (testado via qui-quadrado + V de Cramér, B.9) - a associação existe mas não é forte o bastante pra os clusters serem só "abertura/meio-jogo/final" disfarçados.

