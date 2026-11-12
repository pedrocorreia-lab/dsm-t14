# Como usar o Claude Code (app Claude, separador Code) neste projeto

O grupo usa o Claude Code através do separador **Code** da app Claude, não pelo terminal. É o mesmo
Claude Code, com uma interface gráfica: lê o `CLAUDE.md` da raiz em todas as sessões e respeita as
regras do `.claude/settings.json`. Por isso não é preciso repetir o contexto do projeto nos prompts.
Se o Claude Code fizer algo errado mais do que uma vez, a correção certa é acrescentar uma linha ao
`CLAUDE.md` (num commit próprio).

## Abrir uma sessão

1. No PowerShell, na pasta do repositório, muda para o teu branch (`git switch ws-...`) e faz `git pull`.
2. Na app, separador **Code**: ambiente **Local**, pasta = raiz do repositório, modelo **Fable**.
3. Modo de permissões: começa em **Ask permissions** (pode aparecer como *Manual*).

Se a app oferecer trabalhar numa *worktree* ou criar um branch novo para a sessão, não aceites:
trabalha sempre diretamente no teu branch, para o `git` ficar simples para todos.

## O ciclo de trabalho

1. **Explorar e planear em Plan mode.** Escolhe *Plan mode* no seletor de modo de permissões. Neste
   modo o Claude Code lê ficheiros e responde, mas não altera nada. Pede-lhe um plano por passos e
   corrige o que estiver errado antes de o aprovar.
2. **Implementar um passo de cada vez.** Volta a *Ask permissions* e pede só o passo seguinte, com os
   testes desse passo.
3. **Verificar antes de aceitar.** No painel de diff vês cada alteração e podes aceitar ou rejeitar.
   Confirma que o `pytest` passou e que nada mudou fora das tuas pastas. Se não percebes uma linha,
   pergunta antes de aceitar: na defesa oral qualquer pessoa pode ser questionada sobre qualquer parte
   do código.
4. **Commit e próximo passo.** Pede o commit com mensagem `WS-X: ...`. O `git push` fazes tu no
   PowerShell no fim do dia.

Quando já confiares no fluxo, podes usar *Auto accept edits* para passos pequenos. Para comandos que
apagam ou instalam coisas, continua a aprovar um a um.

## Gerir as sessões

- **Uma tarefa, uma sessão.** Quando mudas de tarefa, abre uma sessão nova em vez de continuar a mesma.
  Conversas longas com assuntos misturados dão piores resultados.
- **Passar o estado de uma sessão para a seguinte.** Antes de fechar uma tarefa grande a meio, pede:
  *"escreve o estado atual e os próximos passos em docs/progress-ws-x.md"*. Na sessão nova começa com
  *"lê docs/progress-ws-x.md e continua"*.
- O indicador junto ao seletor de modelo mostra quanto do contexto já está ocupado. Perto do limite,
  é altura de passar para uma sessão nova da forma acima.
- Podes interromper o Claude Code a qualquer momento (botão de parar) se ele for pelo caminho errado.

## Prompts que funcionam bem aqui

- Ser concreto sobre o critério de sucesso: *"o teste X tem de passar"*, *"o output tem de ter estas
  colunas"*, *"o R0 tem de dar exatamente as mesmas previsões que o baseline"*.
- Pedir explicações em português e código em inglês: *"explica-me em português o que mudaste e porquê"*.
- Para corridas longas: *"antes de correr, diz-me quantas runs são e quanto tempo estimas; começa pelo
  smoke.yaml"*.
- Para dúvidas de método (definir uma métrica, escolher um parâmetro): pedir opções com prós e contras,
  decidir em grupo e registar em `docs/DECISIONS.md`. Não deixar o Claude Code decidir sozinho.

## O que não fazer

- Não aprovar comandos que não percebes, sobretudo `git push --force`, apagar pastas ou instalar
  pacotes fora do `.venv`.
- Não usar o ambiente **Remote**: os dados, o venv e os resultados estão no teu PC.
- Não pedir ao Claude Code para inventar referências. Qualquer paper citado tem de ser aberto e lido.
- Não colar dados pessoais nem passwords.

## Proteções já configuradas

O `.claude/settings.json` (partilhado no repositório) impede o Claude Code de editar `src/baseline/`.
Se alguma vez ele disser que não consegue editar um ficheiro aí, está a funcionar como devia.

## Registo para o AI-use statement

No fim de cada sessão: *"acrescenta 1–3 linhas ao docs/AI_USE.md sobre o que fizeste hoje"*. Esse
ficheiro serve de base à declaração de uso de IA que o professor exige na entrega final.
