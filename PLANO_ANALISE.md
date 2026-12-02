# Plano fixado antes de executar as etapas 3 e 4

- Amostra: apenas treino (70%). Teste reservado para a etapa 7.
- Contraste principal: qualquer email vs. nenhum. Robustez: cada email vs. nenhum.
- Outcomes coprimários: conversão e visita. Secundário: gasto.
- Subgrupos: recência (1-4, 5-8, 9-12), gasto anterior (tercis do treino),
  cliente novo, categoria comprada, canal, região.
- Etapa 3: diferença de médias (IC 95%, erro de Neyman); regressão ajustada com
  covariáveis centradas e interagidas com o tratamento (HC3); bootstrap para gasto.
- Etapa 4: efeito por subgrupo e teste de Wald (HC3) de interação por atributo.
  Escala principal: diferença absoluta (modelo linear). Escala relativa: logit.
- Multiplicidade: família = 6 atributos x 2 outcomes coprimários = 12 testes do
  contraste principal. Holm e BH, alfa = 5%. O restante é exploratório: gasto,
  emails separados e logit são corrigidos à parte, dentro de cada bloco.
- Teste global: todas as interações em conjunto, por outcome.
- Transparência: antes deste plano já haviam sido vistas as taxas médias por braço
  no treino (etapa 1); nenhum resultado por subgrupo havia sido visto.

# Plano fixado antes de executar as etapas 5 a 7 (versão de desenvolvimento)

- Amostra: só treino. Teste continua fechado. Contraste: qualquer email vs. nenhum.
- Avaliação: previsões out-of-fold, 5 folds x 5 repetições, estratificados por braço e outcome.
- Modelos: S-learner, T-learner (logística com interações no S; LightGBM), uplift tree e
  uplift random forest (KL, causalml), causal forest (econml).
- Baselines: resposta (P(Y=1) ajustado em todos, sem usar o tratamento; logística e LightGBM), aleatório.
- Hiperparâmetros fixos e conservadores, iguais para todos os outcomes; sem tuning nesta versão.
- Métrica: Qini = área entre a curva de ganho incremental e a linha aleatória, por cliente
  (p.p.). Ganho em q: taxa_t - taxa_c entre os top q, multiplicada por q. AUUC = área total.
- IC 95%: bootstrap (500) dos clientes sobre o ranking médio das repetições; não reajusta os
  modelos, logo não cobre toda a variação de treino. Desvio entre repetições reportado à parte.
- Comparações pareadas no mesmo bootstrap: cada modelo contra a resposta logística.
- Teste do sinal global: linha aleatória = Qini 0.

# Plano fixado antes do tuning, do teste final e do Criteo

Transparência: escrito depois de ver o Qini out-of-fold do treino; outcomes do teste não analisados.

- Tuning: grade pequena por modelo e outcome, só treino, CV 5 folds x 2 repetições. Uplift:
  maior Qini médio. Resposta: menor log loss (não usa o tratamento). Escolhas gravadas em JSON.
- Teste final: modelos congelados, reajustados nos 44.800 do treino, pontuam o teste uma vez.
  Outcomes coprimários visita e conversão. IC 95% bootstrap (1000), pareado.
- Comparação principal: cada um dos 7 modelos de uplift (e grf) contra a resposta logística,
  por outcome. IC simultâneo (max-t) por outcome para os 8 contrastes; e IC pontual.
- Regra: "supera" só se o IC simultâneo da diferença de Qini excluir zero.
- Lucro (por cliente da base): V x ganho de conversão(q) - C x q. Base: V = US$ 36 (gasto médio por
  comprador no treino, ~US$ 119, x margem suposta de 30%), C = US$ 0,10. Faixa C/V: 0,0005 a 0,012.
  A fração q é escolhida no treino (out-of-fold) e aplicada ao teste. Referências: todos e ninguém.
- Sensibilidade: fração 10-100%; C/V; tamanho do treino 10/25/50/100% (5 sorteios).
- grf (R): calibração no treino; pontua o teste.
- Criteo v2.1: amostra aleatória de 2 milhões para treino e 3 milhões para teste, hiperparâmetros
  fixos da versão de desenvolvimento, sem tuning. SMD e SRM antes. Mesmas métricas.
- Nada volta a ser ajustado depois de ver o teste. Mudanças futuras serão rotuladas pós-teste.

# Registros pós-teste / desvios (01/12/2026)
- Diagnóstico pós-teste: 40 re-sorteios 70/30 de toda a base, para medir a variação do split.
  Não muda nenhuma escolha. Hiperparâmetros já congelados.
- Criteo, desvio decidido antes de ver resultados: as três árvores/florestas treinam em 500 mil das
  2 milhões de linhas, por memória (16 GB); os demais usam as 2 milhões.
- Criteo, pós-resultado: SMD até 0,049 motivou checagem de propensão e Qini com IPW (src/criteo_ipw.py).

# Simulação semi-sintética: plano fixado antes de rodar (pós-teste, complementar)
- Pergunta: em que condições ordenar por uplift supera ordenar por propensão?
- Clientes: covariáveis reais do Hillstrom. Índice de propensão b(x): logística de visita no controle do TREINO.
- Efeito: tau = ATE x (1 + cv x h(x)); h = rho x b + raiz(1-rho²) x e, com e(x) ortogonal a b. ATE = 50% da taxa base.
  Duas formas de e(x): linear e não linear (limiares e interações). Probabilidades truncadas em [0; 1].
- Fatores: cv 0/0,25/0,5/1; rho -0,5/0/0,5/0,9; taxa base 0,5%/5%/15%; treino 5/20/45/200 mil; 20 repetições.
  Tratados 2/3. Com cv = 0, rho não se aplica.
- Modelos: S-learner e resposta, logística e LightGBM (hiperparâmetros fixos); oráculo (tau verdadeiro).
- Avaliação com tau VERDADEIRO nos 64 mil clientes: Qini / ATE, ganho em 10/20/30/50%,
  lucro no melhor corte para custo C/(V x ATE) = 0,5/1/1,5.
- Comparação pareada dentro da mesma família. "Vence"/"perde": IC 95% da diferença (t, 20 rep.) exclui zero
  E |diferença| >= 0,01 (Qini/ATE). Senão "empate". Sem correção múltipla: o mapa é descritivo.
- Todas as células são reportadas.

- 01/12/2026: simulação pausada a pedido (SIGSTOP), antes de produzir qualquer resultado; nenhum resultado parcial foi lido.
- 01/12/2026: simulação retomada (SIGCONT), mesmo plano e mesma grade.
- Simulação concluída: 312 cenários, 5 de 6240 rodadas sem modelo (menos de 3 eventos em um braço), checagens em src/check_sim.py. Figuras médias sobre células: descritivas.

# Estimação de rho: plano fixado antes de aplicar aos dados reais (pós-teste, exploratório)
- rho = corr(tau(x), p0(x)); cv = dp(tau)/ATE; p0 = resposta sem tratamento. Mesma definição da simulação.
- Estimador: projeção linear por braço, y ~ Zb (Z centrado). Momentos com correção do viés de ruído:
  V0 = a0'S a0 - tr(S Va0); Vt = b'S b - tr(S(Va1+Va0)); C = b'S a0 + tr(S Va0); rho = C/raiz(V0 Vt).
  Va = covariância HC0. IC: jackknife por 100 grupos (normal 95%).
- Identificável só se o limite inferior de 95% (unilateral, z=1,645) de Vt E de V0 for > 0. Senão reportar
  "não identificável"; o sinal de C ainda é informativo. rho não é truncado; valores fora de [-1, 1] são reportados.
- Validação ANTES de aplicar: simulador com n = 64 mil, taxas 0,5%/5%/15%, cv 0,25/0,5/1, rho -0,5/0/0,5/0,9,
  efeito linear e não linear, 200 repetições: fração identificável, viés, cobertura do IC.
- Aplicação: Hillstrom 64 mil (treino + teste; já exploratório) e só treino; visita e conversão; any, mens, womens.
  Base A: efeitos principais (primária). Base B: A + interações duas a duas (sensibilidade).
- Criteo: 3 milhões de teste da amostra; covariáveis em decis; bruto e IPW (propensão LightGBM treinada nos 2 milhões,
  tratada como conhecida). Primária: IPW.
- Validação de rho feita antes de aplicar (results/tables/rho_validation.csv): cobertura ~92% no caso linear (5-15%), abaixo do nominal no não linear (|rho| inflado); a 0,5% quase nunca identificável.

# Previsão registrada antes de rodar (a partir de rho e do mapa da simulação; exploratória, mesmos dados)
- Visita, S-learner logit menos resposta logit, 40 re-sorteios, por email: vantagem no feminino > no masculino (Qini/ATE).
- Falha da previsão se a diferença média (feminino - masculino) for <= 0. Desvio: no Criteo, rho em duas metades de 1,5 mi (memória).
