# Guia de instalação — reproduzir o ambiente do projeto

Objetivo: no fim deste guia tens o repositório do grupo clonado, o mesmo Python e exatamente os mesmos
pacotes que o Pedro, os testes a passar e o Claude Code (separador **Code** da app Claude) aberto no
projeto com o Fable. Demora cerca de 20–30 minutos.

**Só podes fazer os passos 3 a 7 depois de o Pedro avisar que o repositório está no GitHub.** Os
passos 1 e 2 podes fazer já.

Os comandos são para **Windows (PowerShell)**. No fim há uma secção para macOS.

| Peça | Versão de referência |
|---|---|
| Python | 3.11 (o Pedro tem a 3.11.5) |
| Pacotes | os do `requirements-lock.txt` do repositório, com versões exatas |
| Claude Code | separador **Code** da app Claude, ambiente **Local**, modelo **Fable** |

---

## Passo 1 — Instalar o que falta (só uma vez)

1. **Git for Windows**: https://git-scm.com/downloads/win (opções por defeito). A app Claude também
   precisa dele para trabalhar com pastas do teu PC.
2. **App Claude** (desktop): https://claude.ai/download. Faz login com a tua conta e confirma que
   aparece o separador **Code**.
3. **Python 3.11**: vê primeiro se já tens um. No PowerShell:

```powershell
py -0
& "$HOME\anaconda3\python.exe" --version
```

- Se o `py -0` mostrar uma linha com **3.11**, já tens. Vais usar `py -3.11` no passo 4.
- Se não, mas o segundo comando mostrar **Python 3.11.x**, também tens (é o caso do Pedro). Vais usar
  o Python do Anaconda no passo 4.
- Se nenhum dos dois der 3.11, instala-o: https://www.python.org/downloads/release/python-3119/ →
  "Windows installer (64-bit)". É a última versão 3.11 com instalador para Windows. Deixa marcada a
  opção que instala o lançador `py` (vem marcada por defeito). Depois fecha e reabre o PowerShell e
  confirma com `py -0`.

> Se aparecer `(base)` no início da linha do PowerShell, o Anaconda está ativo. Corre `conda deactivate`
> antes de continuar. Se aparecer `(.venv)`, corre `deactivate`.

## Passo 2 — Aceitar o convite e identificar-te no Git

1. Aceita o convite de colaborador do repositório que recebeste por email no GitHub.
2. Diz ao Git quem és (usa o mesmo email da conta GitHub):

```powershell
git config --global user.name "O Teu Nome"
git config --global user.email "o-teu-email@exemplo.com"
```

## Passo 3 — Clonar o repositório do grupo

Escolhe uma pasta, de preferência **sem acentos** no caminho.

```powershell
mkdir C:\dsm
cd C:\dsm
git clone https://github.com/<UTILIZADOR-DO-PEDRO>/dsm-t14.git
cd dsm-t14
```

O link exato está na página do repositório, botão verde **Code**. Na primeira vez o Git abre uma janela
para fazeres login no GitHub.

## Passo 4 — Criar o ambiente virtual e instalar os pacotes

Ainda dentro de `C:\dsm\dsm-t14`, cria o venv com **um** destes comandos, conforme o que viste no passo 1:

```powershell
py -3.11 -m venv .venv                              # se o py -0 mostrou 3.11
& "$HOME\anaconda3\python.exe" -m venv .venv        # se a 3.11 é a do Anaconda
```

Depois instala exatamente os mesmos pacotes que o Pedro:

```powershell
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
```

**Regra de ouro do projeto:** chama sempre o Python como `.\.venv\Scripts\python.exe`. Assim nunca há
dúvida se estás a usar o venv ou o Anaconda.

## Passo 5 — Confirmar que o ambiente está igual ao do Pedro

```powershell
.\.venv\Scripts\python.exe --version
.\.venv\Scripts\python.exe -c "import numpy, river; print('numpy', numpy.__version__, '| river', river.__version__)"
.\.venv\Scripts\python.exe -m pytest -q
```

- A versão tem de ser **3.11.x** e as do numpy e do river iguais às do `requirements-lock.txt`.
- O `pytest` tem de terminar com todos os testes a passar (`passed`, sem `failed`). Um destes testes
  confirma que o baseline copiado faz exatamente as mesmas previsões que o original.
- Envia o output destes três comandos ao Pedro. Se algo for diferente, resolve-se já, antes de começar
  a programar.

## Passo 6 — Mudar para o teu branch de trabalho

Cada pessoa trabalha no seu branch (ver `docs/TASKS.md`):

```powershell
git switch ws-b-runner        # Pessoa B
# git switch ws-c-analysis    # Pessoa C
# git switch ws-a-model       # Pessoa A
```

A app Claude trabalha sobre o branch que estiver ativo na pasta, por isso faz sempre isto **antes** de
abrir a sessão.

## Passo 7 — Abrir o projeto na app Claude

1. Abre a app Claude e clica no separador **Code**.
2. Ambiente: **Local** (os ficheiros e o venv estão no teu PC; não uses Remote).
3. **Select folder** → `C:\dsm\dsm-t14` (a raiz do repositório, para a app ler o `CLAUDE.md`).
4. Modelo: **Fable**, no seletor ao lado do botão de enviar.
5. Modo de permissões: **Ask permissions** (pode aparecer como *Manual*). Assim aprovas cada alteração
   e cada comando.

Primeira mensagem, para confirmar que está tudo bem (cola tal e qual):

```
Lê o CLAUDE.md e o docs/TASKS.md. Diz-me em 5 linhas qual é o meu workstream, que pastas posso
alterar e que comando uso para correr os testes. Não alteres nenhum ficheiro.
```

Depois lê o `docs/CLAUDE_CODE.md` (5 minutos) e usa o prompt de arranque do teu workstream em
`docs/TASKS.md`.

## Passo 8 (opcional) — PyCharm

**File → Open** → escolhe `C:\dsm\dsm-t14` como projeto próprio. Depois **Settings → Project → Python
Interpreter → Add Interpreter → Add Local Interpreter → Select existing** e aponta para
`C:\dsm\dsm-t14\.venv\Scripts\python.exe`. Corre os scripts pelo terminal a partir da raiz, não pelo
botão verde Run (que muda a pasta de trabalho).

---

## Rotina diária

No PowerShell:

```powershell
cd C:\dsm\dsm-t14
git switch <o-teu-branch>
git pull
git merge origin/main               # traz as alterações já aprovadas dos outros
.\.venv\Scripts\python.exe -m pytest -q
```

Depois abre uma sessão nova no separador **Code** da app, na mesma pasta, com o Fable.

No fim do dia: pede ao Claude Code para fazer commit (`WS-X: ...`) e depois faz `git push` no
PowerShell. Quando uma parte estiver pronta, abre um Pull Request para `main` no GitHub.

Se o `requirements-lock.txt` mudar depois de um `git pull` ou `git merge`, reinstala:
`.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt`.

## Problemas comuns

| Sintoma | Causa provável | Solução |
|---|---|---|
| `No suitable Python runtime found` | O `py` não conhece a 3.11 (por exemplo, a do Anaconda) | Usa `& "$HOME\anaconda3\python.exe" -m venv .venv` ou instala a 3.11.9 |
| O erro mostra `...\anaconda3\python.exe` a correr scripts | Estás a usar o Python do Anaconda em vez do venv | Usa `.\.venv\Scripts\python.exe` e `conda deactivate` |
| Pacotes não instalam | Python que não é 3.11 | Apaga a pasta `.venv` e recria-a com um Python 3.11 |
| A app não deixa escolher uma pasta local | Falta o Git for Windows | Instala o Git e reinicia a app |
| O Fable não aparece no seletor | App desatualizada ou conta sem acesso | Atualiza a app; confirma o plano da conta |
| `No module named 'src'` | Comando corrido fora da raiz | `cd C:\dsm\dsm-t14` e corre de novo |
| Elec2 falha a descarregar | Sem internet na primeira execução | O `river` descarrega-o uma vez; liga-te à internet |

## macOS

1. Instala o Python 3.11.9 de https://www.python.org/downloads/release/python-3119/
   ("macOS 64-bit universal2 installer") e a app Claude.
2. Cria o venv com `python3.11 -m venv .venv` e troca `.\.venv\Scripts\python.exe` por
   `.venv/bin/python` em todos os comandos.
3. Se a instalação do `requirements-lock.txt` falhar por causa de algum pacote só de Windows, instala
   com `.venv/bin/python -m pip install -r requirements.txt` e avisa o Pedro das versões que ficaram.
