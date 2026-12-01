# Divisão do trabalho — 3 workstreams independentes

## Ideia geral

O projeto divide-se em três partes que só se tocam através de **contratos** fixos (`src/contracts.py`,
descritos no `CLAUDE.md` §4). Enquanto ninguém mudar os contratos, cada pessoa pode trabalhar sozinha,
testar a sua parte sem as outras, e no fim as três peças encaixam.

```
 WS-B  streams + triggers ──► runner prequencial ──► results/runs/<run_id>/*.csv|json ──► WS-C  métricas, estatística, figuras
                                   ▲
 WS-A  modelo instrumentado + R0–R4 (make_model)
```

| | Pessoa A | Pessoa B | Pessoa C |
|---|---|---|---|
| Workstream | Modelo e respostas estruturais | Streams, detetor, runner e protocolo | Métricas, estatística, figuras e tabelas |
| Branch | `ws-a-model` | `ws-b-runner` | `ws-c-analysis` |
| Pastas | `src/proposed/` | `src/utils/`, `experiments/run_experiments.py`, `experiments/configs/` | `src/analysis/`, `experiments/analyze.py`, `tests/fixtures/` |
| Precisa dos outros para testar? | Não (usa streams do `river` nos testes) | Não (usa a variante `baseline`, que já existe após o Passo 0) | Não (usa resultados falsos gerados por si) |

---

## Passo 0 — Preparar o repositório (Pedro, antes de toda a gente, ~1 h)

Isto é o que torna o resto independente: cria a estrutura, copia o baseline intacto e escreve os
contratos. Depois disso os outros só clonam.

1. No GitHub, criar um repositório **privado** vazio `dsm-t14` (sem README). Em
   **Settings → Collaborators** convidar as Pessoas B e C (e o resto do grupo).
2. No PC: criar a pasta do repositório, pôr lá o `CLAUDE.md` e a pasta `docs/` deste kit (**a pasta
   `.claude/` ainda não**, porque bloqueia escritas em `src/baseline/`) e criar o venv com Python 3.11
   (ver `docs/SETUP.md`, passo 4). Depois, na app Claude, separador **Code**: ambiente **Local**, essa
   pasta, modelo **Fable**, modo **Ask permissions**.
3. Colar este prompt:

```
Estamos no Passo 0 do docs/TASKS.md. Lê o CLAUDE.md inteiro antes de começar. Quero só a estrutura
e os contratos, sem implementar nenhum workstream.

1. git init -b main; cria .gitignore (.venv/, __pycache__/, .idea/, results/runs/, *.pyc).
2. Clona https://github.com/pdecampossouza/UnimNeuron-EvolvingNF para uma pasta temporária fora do
   repo. Copia SEM ALTERAÇÕES ENF_UnimNeuron_Safe.py, ENF_UnimNeuron_PA.py e operators.py para
   src/baseline/. Cria src/baseline/UPSTREAM.md com o URL, o hash do commit e a data, e a frase
   "Files in this folder are verbatim copies and must never be edited."
3. Cria a estrutura: src/{__init__.py, contracts.py}, src/baseline/__init__.py,
   src/proposed/{__init__.py, adapters.py, factory.py}, src/utils/__init__.py,
   src/analysis/__init__.py, experiments/{__init__.py, configs/}, results/{tables,figures}/.gitkeep,
   tests/{__init__.py, fixtures/}, paper/.gitkeep, docs/DECISIONS.md, docs/AI_USE.md, README.md (stub).
4. src/contracts.py: exatamente os Protocols, a dataclass StreamData e EVENT_COLUMNS/EVENT_TYPES do
   CLAUDE.md §4, com docstrings que explicam a ordem test-then-train.
5. src/proposed/adapters.py: BaselineAdapter que envolve EvolvingNeuroFuzzyUnimSafe original
   (max_rules=5, tau_merge=0.62) e expõe predict_one/learn_one/on_drift (no-op)/n_rules_/events=[].
   src/proposed/factory.py: make_model() que devolve o BaselineAdapter para "baseline" e levanta
   NotImplementedError("WS-A") para R0–R4.
6. requirements.txt: o do upstream + pytest, pandas, pyyaml. Instala no .venv (Python 3.11) e fixa a
   versão exata do river que ficou instalada. Gera também requirements-lock.txt com
   ".\.venv\Scripts\python.exe -m pip freeze". pytest.ini com pythonpath = . e testpaths = tests.
7. tests/test_baseline_equivalence.py: num stream SEA do river com 2000 amostras e seed fixa, o
   BaselineAdapter tem de dar exatamente as mesmas previsões e o mesmo n_rules_ a cada passo que a
   classe original chamada com predict/partial_fit. Corre o pytest até passar.
8. Primeiro commit em main ("Step 0: structure, vendored baseline, contracts"). Ainda não cries
   branches nem faças push.
```

4. No PowerShell, na raiz do repositório: criar a pasta `.claude/` (impede o Claude Code de editar
   `src/baseline/`), fazer commit e criar os três branches:
   ```powershell
   mkdir .claude
   Set-Content .claude\settings.json '{ "permissions": { "deny": [ "Edit(/src/baseline/**)" ] } }'
   git add .claude; git commit -m "Protect baseline folder"
   git branch ws-a-model; git branch ws-b-runner; git branch ws-c-analysis
   ```
5. Fazer `git remote add origin ...` e `git push -u origin --all`.
6. Avisar o grupo: podem seguir o `docs/SETUP.md`.

**Checklist do Passo 0:** `pytest` passa · `src/baseline/` igual ao upstream · `requirements-lock.txt`
e `.claude/settings.json` no repositório · 3 branches no GitHub · B e C aceitaram o convite.

---

## WS-A — Modelo instrumentado e respostas R0–R4 (Pessoa A)

**Entrega:** `src/proposed/instrumented.py`, `src/proposed/responses.py`, `make_model()` completo,
testes `tests/test_proposed_*.py`.

1. **`InstrumentedSafe`** — subclasse de `EvolvingNeuroFuzzyUnimSafe` (em `src/proposed/`, sem tocar
   em `src/baseline/`) que acrescenta, por regra: `rule_id`, `born_t`, `last_active_t` e um
   `decayed_support` ($s_i \leftarrow \lambda s_i + a_i$). Regista em `self.events` cada `create`,
   `remove_cap` e `merge` (colunas `EVENT_COLUMNS`). Implementa `predict_one`, `learn_one` e
   `on_drift(t)`, que delega numa estratégia de resposta.
2. **Requisito crítico:** com `R0` (sem resposta) o `InstrumentedSafe` tem de fazer **exatamente as
   mesmas previsões e o mesmo número de regras** que o baseline. É isto que garante que qualquer
   diferença vem da resposta e não da instrumentação.
3. **Respostas** (valores por defeito vão para o config e congelam no M6):

| Resposta | O que faz depois de um alarme em $t$ | Parâmetros por defeito |
|---|---|---|
| R0 Detector only | Nada; só regista `drift_response` | — |
| R1 Protect | Durante $G$ amostras, regras criadas depois do alarme não podem ser removidas pelo cap; o cap remove a de menor suporte entre as não protegidas (se todas estiverem protegidas, regra original) | $G=500$ |
| R2 Prune | Remove regras sem ativação nas últimas $W$ amostras (fica sempre $\geq 1$); durante $G$ amostras o cap remove a mais "parada" (`last_active_t` mais antigo) em vez da de menor suporte | $W=500$, $G=500$ |
| R3 Recalibrate | Reinicia `global_mean`, `global_X2` e `K` a partir das últimas $B$ amostras (buffer próprio), para o critério de criação deixar de refletir o conceito antigo | $B=200$ |
| R4 Partial reset | Mantém só as $k$ regras com maior `decayed_support`; remove as restantes (`reset_remove`) | $k=2$, $\lambda=0.99$ |

   "Regra ativada" tem de ter uma definição única (por exemplo, ativação $\geq$ `act_min_update`);
   escrevam a escolha em `docs/DECISIONS.md`.
4. **Testes mínimos:** equivalência R0 vs baseline (2 streams, 3000 amostras); cada resposta altera o
   estado como esperado num caso pequeno construído à mão; R1 protege mesmo a regra nova; R4 deixa
   exatamente $k$ regras; todos os eventos têm as colunas do contrato; `make_model` devolve objetos que
   cumprem o `StreamModel`.

**Prompt de arranque** (antes, no PowerShell: `git switch ws-a-model`; depois, app Claude → Code → Local → pasta do repositório → Fable → *Plan mode*):

```
Sou a Pessoa A. Lê o CLAUDE.md, a secção WS-A do docs/TASKS.md, src/contracts.py,
src/baseline/ENF_UnimNeuron_Safe.py e src/proposed/. Antes de escrever código, explica-me em
português, em poucas linhas, como funcionam _update_one, _create_rule e _maybe_merge_last_rule e
quais os pontos exatos onde cada resposta R1–R4 se liga. Depois propõe um plano por passos.
Ordem de implementação: (1) InstrumentedSafe + teste de equivalência com R0; (2) R1 + testes;
(3) R2, R3, R4 + testes; (4) make_model completo. Faz commit no fim de cada passo e corre o pytest
antes de cada commit. Não alteres nada fora de src/proposed/ e tests/test_proposed_*.py.
```

---

## WS-B — Streams, detetor, runner e protocolo (Pessoa B)

**Entrega:** `src/utils/streams.py`, `src/utils/triggers.py`, `src/utils/prequential.py`,
`experiments/run_experiments.py`, `experiments/configs/{smoke,mve,full}.yaml`, testes
`tests/test_utils_*.py`.

1. **Streams** com `make_stream(name, seed, n, scaling) -> StreamData`, todos com pontos de drift
   conhecidos e **mudança de conceito real** (atenção: os streams de "drift" do repositório original
   não têm drift verdadeiro, ver `CLAUDE.md` §2).

| Nome | Construção (river) | Tipo |
|---|---|---|
| `sea_abrupt` | `ConceptDriftStream(SEA(variant=0), SEA(variant=2), position=n/2, width=1)` | abrupt |
| `agrawal_abrupt` | Agrawal com `classification_function` diferente antes/depois, `width=1` | abrupt |
| `agrawal_gradual` | Igual, com `width=1000` | gradual |
| `rbf_incremental` | `RandomRBFDrift(change_speed>0)` (drift contínuo; sem ponto único) | incremental |
| `sea_recurring` | A → B → A (dois `ConceptDriftStream` encadeados, drifts em n/3 e 2n/3) | recurring |
| `sea_none` | `SEA(variant=0)` sem drift (todos os alarmes são falsos) | none |
| `elec2` | `river.datasets.Elec2` (real; pontos de drift desconhecidos) | unknown |

   Labels codificados em 0..C−1 como no original. Escalamento com duas opções no config
   (`global` igual ao baseline, `warmup` ajustado só nas primeiras amostras); a escolha final é do
   grupo no M6.
2. **Triggers** (`make_trigger`): `adwin` (`river.drift.ADWIN` sobre o erro 0/1, delta fixo no config),
   `oracle` (dispara nos `drift_points`, com atraso opcional), `random` (dispara o mesmo número de vezes
   que o ADWIN disparou no mesmo stream/seed com R0, em posições aleatórias com seed), `none`.
3. **Runner prequencial:** a ordem exata do `CLAUDE.md` §3.2; escreve os ficheiros exatamente no
   formato do §4; mede `us_per_sample` com `time.perf_counter`; mede `peak_mem_kb` com `tracemalloc`
   **num passo separado** (só se `measure_memory: true`), porque o `tracemalloc` atrasa o tempo;
   nunca reescreve uma run existente; `--jobs N` para correr em paralelo (no Windows o código tem de
   estar dentro de `if __name__ == "__main__":`); `--dry-run` lista as runs sem as correr.
4. **Configs:** `smoke.yaml` (1 stream, 1 seed, $n=1000$, todas as variantes, para testar a integração
   em segundos); `mve.yaml` (`sea_abrupt`, $n=10\,000$, drift em 5000, seeds 1–5, `baseline`, `R0`,
   `R1` com `adwin`); `full.yaml` (todos os streams, seeds 1–10, todas as variantes; `oracle` e
   `random` só nos streams sintéticos com drift). Seeds de afinação ($\geq 100$) separadas das finais.
5. **Testes mínimos:** os drift points batem certo com a construção; mesma seed → mesmo stream;
   num `DummyModel` o runner nunca chama `learn_one` antes de `predict_one` para a mesma amostra;
   ficheiros com as colunas do contrato; `random` dispara o número pedido de vezes.

**Prompt de arranque** (antes, no PowerShell: `git switch ws-b-runner`; depois, app Claude → Code → Local → pasta do repositório → Fable → *Plan mode*):

```
Sou a Pessoa B. Lê o CLAUDE.md, a secção WS-B do docs/TASKS.md e src/contracts.py. Antes de
escrever código, confirma no river instalado as assinaturas de SEA, Agrawal, ConceptDriftStream,
RandomRBFDrift, Elec2 e drift.ADWIN, e explica-me em português como vais garantir que cada stream
tem mudança de conceito real. Depois propõe um plano por passos. Ordem: (1) streams + testes;
(2) triggers + testes; (3) runner com um DummyModel e com make_model("baseline") + testes;
(4) configs smoke/mve/full e uma execução do smoke.yaml. Commit no fim de cada passo, pytest antes
de cada commit. Não alteres nada fora das tuas pastas.
```

---

## WS-C — Métricas, estatística, figuras e tabelas (Pessoa C)

**Entrega:** `src/analysis/{metrics,stats,plots,tables}.py`, `experiments/analyze.py`,
`tests/fixtures/make_fake_runs.py`, testes `tests/test_analysis_*.py`.

1. **Resultados falsos primeiro.** `make_fake_runs.py` gera pastas `results/runs/<run_id>/` no formato
   exato do contrato, com uma queda e recuperação **conhecidas** (por exemplo, accuracy 0.9, cai para
   0.5 no drift e recupera em 800 amostras). Assim cada métrica é testada contra um valor que se sabe
   de antemão, sem esperar pelos outros.
2. **Métricas** (janela $W=500$, todas parametrizáveis):
   - accuracy e Cohen's $\kappa$ em janela deslizante;
   - nível pré-drift: accuracy nas $W$ amostras antes do drift $d$;
   - queda: nível pré-drift menos o mínimo da accuracy em janela em $[d, d+H)$;
   - tempo de recuperação: amostras desde $d$ até a accuracy em janela voltar a $\geq 95\%$ do nível
     pré-drift (se nunca voltar, marcar como censurado);
   - regras criadas/removidas por janela; churn estrutural nas $H_c$ amostras após cada alarme;
     sobrevivência das regras criadas após um alarme (testa a H1); idade das regras quando são removidas;
   - nº de alarmes e custo dos falsos alarmes (em `sea_none`: variação de accuracy depois de cada alarme);
   - `us_per_sample` e `peak_mem_kb` lidos do `summary.json`.
3. **Estatística:** por stream, comparação das variantes ao longo das seeds (Friedman + Wilcoxon com
   correção de Holm contra `R0`); entre streams, Friedman sobre as médias por stream e diagrama de
   diferença crítica (`scikit-posthocs`); tamanho de efeito (por exemplo, Cliff's $\delta$).
4. **Figuras e tabelas** (PDF vetorial, legíveis numa coluna IEEE): accuracy em janela à volta do drift
   (média ± banda entre seeds, alarmes marcados); nº de regras ao longo do tempo; churn por variante;
   boxplots do tempo de recuperação; tabelas LaTeX `booktabs` em `results/tables/`.

**Prompt de arranque** (antes, no PowerShell: `git switch ws-c-analysis`; depois, app Claude → Code → Local → pasta do repositório → Fable → *Plan mode*):

```
Sou a Pessoa C. Lê o CLAUDE.md (sobretudo o formato de resultados no §4), a secção WS-C do
docs/TASKS.md e src/contracts.py. Antes de escrever código, escreve-me em português a definição
exata de cada métrica, incluindo os casos limite (drift perto do início, recuperação que nunca
acontece, stream sem drift). Depois propõe um plano. Ordem: (1) make_fake_runs.py com valores
conhecidos; (2) metrics.py + testes contra esses valores; (3) stats.py; (4) plots.py e tables.py;
(5) experiments/analyze.py que corre tudo sobre results/runs. Commit no fim de cada passo, pytest
antes de cada commit. Não alteres nada fora das tuas pastas.
```

---

## Integração e calendário

### Até ao M8 (cumprido)

| Data | O quê |
|---|---|
| sex 13 nov | Entrega da proposta (M5). Passo 0 feito e repositório partilhado. |
| 14 – 25 nov | Trabalho em paralelo nos três workstreams; integração no branch `m6-protocol`. |
| qui 26 / sex 27 | M7 (demo) e M8 (relatório de progresso, `paper/m8_report/`). |

### Depois do feedback do professor (1 dez) até à entrega (10 dez)

Protocolo congelado a 1 dez em `docs/DECISIONS.md` (escalamento warmup, `max_rules=5`, métricas de
recuperação com κ, desenho `full_v2*`). Material suplementar em `paper/supplementary/`.

| Data | O quê |
|---|---|
| seg 1 dez | Fases 0–5: protocolo, cenários `gaussian_shift_*`, desenho `full_v2*`, suplementar. |
| ter 2 dez | **Pedro:** corre as runs finais (seeds 1–10, ~45 min). PRs #1–#3 em `main` (revisões até à noite). |
| 2 – 4 dez | **Ana + João:** as 3 alterações ao `analyze.py` (ver abaixo), com testes; correm a análise sobre `results/runs_warmup*`. |
| 2 – 6 dez | **Beatriz + Verónica:** revisão de literatura (Related Work, referências verificadas). **Pedro:** esqueleto do artigo (Fase 6). |
| 5 – 6 dez | Tabelas e figuras finais; resultados e discussão. |
| 7 – 9 dez | Escrita e revisão cruzada do artigo; reprodutibilidade (comandos exatos, README). |
| **qua 10 dez** | **Entrega final (M10):** artigo + código reprodutível. |

### Tarefas por pessoa até 10 dez

- **Pedro (A):** coordenação; runs finais; integração; material suplementar; esqueleto e Method /
  Experimental protocol / Results do artigo.
- **Ana + João (C):** em `experiments/analyze.py` / `src/analysis/`, com testes:
  1. queda e tempo de recuperação calculados com **κ em janela** (definições congeladas no
     `DECISIONS.md`, 2026-12-01: W=500, H=2000, limiar 0.9·L, censura no próximo drift / fim,
     "not learned" se L ≤ 0), ao lado da versão com accuracy;
  2. reportar **separadamente** "aprende melhor antes do drift" (κ nas 1000 amostras antes de d,
     runs ADWIN) e "recupera melhor" (queda, recuperação e κ pós-drift nas runs **oracle**);
  3. juntar as pastas `results/runs_warmup_maxrules{10,20,50}` com `max_rules=5` numa tabela
     (κ antes/depois, regras criadas, sobrevivência, µs/amostra das runs com `--jobs 1`).
  Depois: figuras e tabelas finais; Results com o Pedro.
- **Beatriz + Verónica (B):** revisão de literatura e secção Related Work: evolving fuzzy /
  neuro-fuzzy systems; adaptação estrutural (pruning, merging, reset); deteção de drift (ADWIN);
  avaliação prequencial. Só referências verificadas (nada inventado). Revisão do Introduction.
- **Todos:** revisão cruzada do artigo 7–9 dez; cada um tem de saber explicar qualquer parte na
  defesa oral.

## Regras de colaboração

- Cada um mexe só nas suas pastas. Mudar `src/contracts.py` exige acordo no grupo e um commit só para isso.
- Integra-se por Pull Request para `main`; cada PR é revisto por outra pessoa. Rever o código dos outros
  é também preparação para a defesa oral, onde qualquer membro pode ser questionado sobre qualquer parte.
- Pelo menos uma vez por dia: `git merge origin/main` no teu branch e `pytest`.
- Cada sessão de Claude Code acrescenta 1–3 linhas a `docs/AI_USE.md`.
- Decisões de método (parâmetros, definições, escolhas de streams) vão para `docs/DECISIONS.md`, com data.
