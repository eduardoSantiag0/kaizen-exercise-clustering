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
- Futuramente: utilizar os agrupamentos como base para um sistema de treinamento adaptativo, empregando Bayesian Knowledge Tracing para estimar o domínio individual de cada família de exercícios e algoritmos genéticos para otimizar a composição das sessões de estudo de acordo com as dificuldades de cada jogador.