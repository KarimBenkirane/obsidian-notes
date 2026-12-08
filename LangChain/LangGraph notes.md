## Summary: Why LangGraph Was Created

**Core idea:** LangGraph exists to hit the sweet spot between rigid, deterministic code and fully autonomous agents: flexible enough to be useful, controlled enough to be reliable in production.

### The autonomy spectrum

Eden frames AI systems along a spectrum of how much control the LLM has:

1. **Deterministic code**: No LLM. Fully reliable and controllable, but not flexible, since everything is hard-coded.
2. **LLM call inside code**: Developers still own the control flow; the LLM handles a single task (summarizing, entity extraction).
3. **Chains**: Output of one LLM call feeds the next (e.g., a RAG flow: embed the question, retrieve documents, augment the prompt, generate an answer).
4. **Router**: An LLM decides which branch to take (e.g., database vs. web search). Still one-directional, with no cycles.
5. **Autonomous agents** (AutoGPT, GPT Engineer, BabyAGI): Maximum flexibility, but they rely too heavily on the LLM, so they're unreliable and not seen in production. LLMs are fundamentally statistical, guessing one token at a time.

Everything up to routers is well covered by LangChain. **LangGraph sits in the gap between routers and fully autonomous agents.**

###  What is an agent?

There's no agreed-upon definition, but at its core: **an agent is a control flow where an LLM decides where to go next.**

- **Chain vs. agent:** Chains are one-directional; agents have **cycles**, which give them agentic properties.
- Modern agents typically use **function calling**: you send the LLM descriptions of your tools (name, arguments, purpose, return value), and it tells you which to invoke and with what arguments.

### The ReAct problem

The ReAct paper introduced the basic agent loop: LLM decides whether to use a tool → tool is called → result goes back to the LLM → repeat or answer.

It's very flexible, but _too_ flexible. Every permutation of tool calls is allowed, which leads to common failures:

- Endless loops calling the same tool repeatedly
- Wrong tool choice or wrong arguments
- Hallucinated tools that don't exist
- Causes include poor tool definitions or a weak or non-deterministic LLM

###  The LangGraph solution

Remove one dimension of freedom from the LLM. Instead of letting it do anything, **developers define the flow; the LLM only decides where to go within it.**

- The app is modeled as a **state machine / graph** with **nodes and edges**, and cycles are allowed.
- **State** is shared across nodes and edges, storing intermediate results and giving the LLM context for routing decisions.
- **Conditional edges** let the LLM choose between branches (e.g., node one or node two).
- Result: agent-like reasoning with much higher reliability and resilience.

###  Why LangGraph vs. Airflow, NetworkX, etc.?

It's opinionated toward agentic apps and provides built-in features:

- Controllability and **parallel node execution**
- **Conditional branching** with LLMs
- **Persistence** (stores current and past graph state)
- **Human-in-the-loop** flows
- **Time travel** (replace a step that went wrong)
- **Debugging and tracing** via out-of-the-box LangSmith integration
- You can write **any code** inside nodes, not just LangChain code

Graphs also match how most agent research papers illustrate their ideas, so they're readable and easy to maintain, test, and monitor.

---
# Summary: LangGraph Core Components

**Core idea:** LangGraph lets you build a well-defined control flow (a state machine or graph) where LLMs play a crucial role, either deciding where to go next (non-deterministic) or executing LLM/agent calls inside the flow. Three core components get you started: nodes, edges, and conditional edges.

### The three core components

- **Nodes:** Plain Python functions. They can contain deterministic code, code that calls an LLM, or even a full LLM agent, so you have complete flexibility.
- **Edges:** Connect nodes and define how execution moves through the graph.
- **Conditional edges:** Make dynamic decisions about whether to go to node A or node B. This is where much of LangGraph's flexibility and control over navigation comes from.

**Built-in START and END nodes:** START is the entry point and END is the last node executed. Both are no-ops that don't do any work.

###  State

State is one of the most important concepts. It's a **dictionary** holding whatever information you need to track during the run: node results, temporary values, chat history, and so on.

- Can be simple (just chat history) or complex and fully customized.
- **Shared:** every node and every edge can access it during execution.
- **Local by default** (in the runtime), but can be **persisted** to storage so you can stop a run and resume later from the same point with the same state.

### How nodes interact with state

- Every node **receives the current graph state** as input, containing what it needs to do its work.
- Every node **returns a dictionary** with the keys it wants to update in the state.
- So the state evolves over time, and edges and conditional edges use it to decide where to go next.

### Other concepts coming up in the course

- **Cyclic graphs:** Loops are supported natively, which Eden says was very hard to do with LangChain.
- **Human in the loop:** Human feedback can determine which path the graph takes.
- **Persistence:** Built-in, simple functions for saving graph state, which makes apps more robust and fault tolerant and enables a better user experience.

---

## Reflexion Agent notes:
Le déroulé exact :

1. **`draft`** : Gemini reçoit ton prompt. Grâce à `bind_tools` + `tool_choice`, il est obligé de répondre sous la forme d'un appel à `AnswerQuestion`. ✅
2. **L'`AIMessage`** contient `tool_calls=[{name: "AnswerQuestion", args: {answer, reflection, search_queries}, id: "call_…"}]`. ✅
   - Gemini n'exécute rien. Il écrit seulement une *demande* d'appel. À ce stade, aucun outil n'a tourné.
3. **Passage à `execute_tools`** : ⚠️ ici, ce n'est pas « l'IA qui voit qu'il y a un tool_call ». C'est l'arête que tu as codée en dur :
   ```python
   builder.add_edge("draft", "execute_tools")
   ```
   Le graphe va toujours de `draft` à `execute_tools`. Ensuite, le `ToolNode` lit les `tool_calls` du dernier `AIMessage`, trouve l'outil enregistré sous le nom `"AnswerQuestion"` (`execute_query`) et le lance avec `search_queries`. C'est là que le batch Tavily s'exécute. ✅
4. **Le `ToolMessage`** contient les résultats Tavily, avec `tool_call_id` égal à l'`id` du tool call. ✅
5. **Ce que tu n'as pas mentionné :** le graphe va ensuite à **`revise`**. Le revisor lit tout l'historique (question, draft, résultats Tavily) et produit un `ReviseAnswer`. Puis `event_loop` décide soit de relancer `execute_tools` → `revise`, soit de s'arrêter (`END`).

Pour retenir : **le LLM choisit quoi appeler et avec quels args. Ton code décide quand l'appel est exécuté.**

---
# LangGraph : le state en bref

## Le principe
- Le **state** est un dict partagé par tous les nœuds du graphe.
- Un nœud **lit** le state, puis **renvoie un dict** avec seulement les clés à modifier.
- LangGraph **fusionne** ce dict dans le state, **clé par clé**.
## Lire et écrire

| Format du state | Lire                | Écrire                       |
| --------------- | ------------------- | ---------------------------- |
| `TypedDict`     | `state["question"]` | `return {"documents": docs}` |
| `dataclass`     | `state.question`    | `return {"documents": docs}` |
| `BaseModel`     | `state.question`    | `return {"documents": docs}` |
- **L'écriture se fait toujours avec un dict renvoyé par le nœud.**
- Ne jamais modifier le state directement (`state.documents = ...`, `documents.append(...)`).

Renvoyer plutôt une nouvelle valeur : `return {"documents": documents + [doc]}`.
- Variante : `return Command(update={...}, goto="noeud")` pour mettre à jour **et** choisir la suite.
## La règle de mise à jour (sans reducer)
- **Clé renvoyée** : sa valeur **remplace** l'ancienne (ou la crée si elle n'existait pas).
- **Clé non renvoyée** : elle **reste la même**.
## Les reducers
Un reducer change la façon de fusionner une clé renvoyée. Il se déclare avec `Annotated[type, fonction]`.

| Déclaration                                           | Effet quand la clé est renvoyée                              |
| ----------------------------------------------------- | ------------------------------------------------------------ |
| `docs: list[Document]`                                | **remplace** (par défaut)                                    |
| `docs: Annotated[list[Document], operator.add]`       | **concatène** ancienne + nouvelle                            |
| `messages: Annotated[list[AnyMessage], add_messages]` | **ajoute** les messages (ou remplace s'ils ont le même `id`) |
- Deux nœuds en parallèle qui écrivent la même clé **sans reducer** : erreur (`InvalidUpdateError`).

## MessagesState

```python
class MessagesState(TypedDict):
messages: Annotated[list[AnyMessage], add_messages]
```

- Un `TypedDict` avec une seule clé, `messages`, qui **s'accumule**.
- `return {"messages": [reponse]}` ajoute le message, sans `.append()`.
- Pour ajouter tes propres clés, en hériter :
```python
class State(MessagesState):
documents: list[Document] # écrasé
question: str # écrasé
```

## Garder un historique

| Mécanisme                                | Pendant un run                                         | Entre deux `invoke`                 |
| ---------------------------------------- | ------------------------------------------------------ | ----------------------------------- |
| Clé sans reducer                         | ❌ seule la dernière valeur reste                       | ❌                                   |
| Reducer (`operator.add`, `add_messages`) | ✅ accumule                                             | ❌ sans checkpointer                 |
| **Checkpointer** + `thread_id`           | ✅                                                      | ✅ (même conversation)               |
| **Store**                                | ✅                                                      | ✅ (entre conversations différentes) |
| Trace LangSmith                          | pour **observer** seulement, le graphe ne la relit pas |                                     |

```python
from langgraph.checkpoint.memory import InMemorySaver
app = workflow.compile(checkpointer=InMemorySaver())
config = {"configurable": {"thread_id": "conversation-1"}}
app.invoke({"messages": [("user", "Salut")]}, config)
```

- **Reducer** = comment une clé se met à jour **pendant** un run.
- **Checkpointer** = si le state est conservé **entre** deux runs (mémoire court terme).
- **Store** = mémoire **long terme**, partagée entre conversations.
## Choisir le format du state

| Format      | Valeurs par défaut | Validation des types | Quand l'utiliser                              |
| ----------- | ------------------ | -------------------- | --------------------------------------------- |
| `TypedDict` | ❌                  | ❌                    | **par défaut** (standard LangGraph)           |
| `dataclass` | ✅                  | ❌                    | si les valeurs par défaut simplifient le code |
| `BaseModel` | ✅                  | ✅                    | pour valider des données externes             |
- Avec `TypedDict`, une clé jamais remplie **n'existe pas** : utiliser `state.get("cle")`,
ou passer toutes les clés dans `app.invoke(...)`.
- Avec `BaseModel`, un champ sans valeur par défaut est **obligatoire** dès `app.invoke(...)`.
## Mon CRAG
- `GraphState` est un `TypedDict` **sans reducer** : chaque clé renvoyée est écrasée.
- C'est voulu : `grade_documents` doit **remplacer** la liste par les documents filtrés.
- Pas de checkpointer : chaque question est **indépendante**, aucun historique n'est gardé.
---
## 1. `create_agent` vs deep agents

Ce ne sont pas deux natures d'agent différentes. Un deep agent est un agent `create_agent` auquel on a ajouté des outils et des middlewares prêts à l'emploi.

### `create_agent` : la boucle de base
C'est le pattern ReAct classique :

```
        ┌──────────────┐
input → │    LLM       │ ──(pas de tool call)──→ réponse finale
        └──────┬───────┘
               │ tool call
               ▼
        ┌──────────────┐
        │   Tools      │
        └──────┬───────┘
               └──────→ retour au LLM
```

Tu fournis un modèle, des outils, un system prompt et éventuellement des middlewares. Le LLM décide à chaque tour s'il appelle un outil ou s'il répond. Ça marche bien pour des tâches courtes. Sur des tâches longues, ça s'essouffle : le contexte se remplit, l'agent perd le fil et ne planifie pas.

### `create_deep_agent` : la même boucle, mieux équipée
La librairie `deepagents` appelle `create_agent` en interne et ajoute ce qui fait marcher des agents comme Claude Code, Deep Research ou Manus sur des tâches longues :

| Composant                                                          | Ce que ça apporte                                                                                                                                |
| ------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------ |
| Outil de planning (`write_todos`)                                  | L'agent écrit et met à jour une todo list, ce qui l'aide à garder le cap                                                                         |
| Système de fichiers (`ls`, `read_file`, `write_file`, `edit_file`) | L'agent stocke de gros résultats dans des fichiers au lieu de les garder dans le contexte, puis les relit quand il en a besoin                   |
| Sous-agents (outil `task`)                                         | L'agent délègue une sous-tâche à un agent qui a un contexte propre et vierge, et ne récupère que le résultat. Le contexte principal reste propre |
| System prompt détaillé                                             | Il explique au modèle comment utiliser tout ça                                                                                                   |
| Middlewares de gestion du contexte                                 | Par exemple la summarization quand la conversation devient trop longue                                                                           |

En résumé : **deep agent = `create_agent` + planning + filesystem + subagents + bon prompt**. Les deux reposent sur la même boucle. La différence, c'est l'outillage qui permet de tenir sur des tâches longues et complexes.

---

## 2. Un graphe LangGraph, est-ce un agent ?

**Pas forcément.** LangGraph est un moteur d'orchestration : des nœuds, des arêtes et un état partagé. Ce que tu construis avec peut être un agent ou non. Tout dépend de **qui contrôle le flux d'exécution**.

### Cas 1 : un workflow, pas un agent
Tu fixes le chemin à l'avance dans le code :

```
extraire → résumer → traduire → END
```

Même si chaque nœud appelle un LLM, le LLM ne décide jamais de la suite. C'est un pipeline déterministe, ce qu'on appelle un workflow.

### Cas 2 : un agent
Le LLM décide dynamiquement du chemin, en général via une arête conditionnelle qui boucle :

```
LLM ──(tool call ?)──→ tools ──→ LLM ──→ ... ──→ END
```

Le nombre d'itérations et les outils appelés ne sont pas connus à l'avance. C'est le modèle qui pilote, donc c'est un agent.

### Le point qui fait le lien
`create_agent` (et donc aussi `create_deep_agent`) **renvoie un graphe LangGraph compilé** (`CompiledStateGraph`). Un agent est donc un type particulier de graphe : celui qui a la boucle LLM ↔ tools. Tu peux aussi :
- construire cette boucle toi-même à la main avec `StateGraph`, ce qui revient au même agent avec plus de contrôle ;
- mettre un agent comme nœud d'un graphe plus grand (subgraph), pour faire du multi-agent ou un workflow qui contient des étapes agentiques.

**Règle simple :** si c'est toi (le code) qui décides de l'étape suivante, c'est un workflow. Si c'est le LLM, c'est un agent. LangGraph sert à construire l'un comme l'autre, et souvent un mélange des deux.

---
**Un MCP donne des capacités à l'agent. Un skill lui donne un savoir-faire.**

|                      | **MCP**                                                                                                         | **Skill**                                                                                      |
| -------------------- | --------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------- |
| **C'est quoi**       | Un **serveur** qui expose des outils (et des données)                                                           | Un **dossier** avec un `SKILL.md` : des instructions en markdown, plus des fichiers optionnels |
| **Ça apporte**       | Des **actions** : interroger une base, envoyer un mail, appeler une API                                         | Une **méthode** : comment faire une revue SQL, rédiger un rapport, suivre une procédure        |
| **Le modèle voit**   | Par défaut, la définition complète de chaque outil, **à chaque appel** (voir ci-dessous : ça dépend du harness) | Seulement **le nom et la description**, jusqu'à ce qu'il en ait besoin                         |
| **Activation**       | Le LLM fait un **tool call** vers l'outil                                                                       | Le LLM fait un **`read_file`** sur le `SKILL.md`                                               |
| **Coût en contexte** | Élevé : beaucoup d'outils remplissent vite la fenêtre                                                           | Très faible tant que le skill n'est pas utilisé                                                |
| **Exécution**        | Du code tourne côté serveur                                                                                     | Rien ne s'exécute : c'est du texte que le modèle suit                                          |

**Point commun :** dans les deux cas, c'est **le LLM qui décide** de s'en servir, en lisant des descriptions.

**Pourquoi les skills sont si intéressants :** on peut en avoir des dizaines pour presque rien en contexte, alors que 50 tools MCP remplissent vite la fenêtre. Certains harness, dont Claude Code, chargent d'ailleurs les tools MCP à la demande pour cette raison.

**Ce qui est envoyé au modèle dépend du harness, pas du protocole MCP :**

| Harness                                                                                     | Tools MCP                                                                                                |
| ------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------- |
| **LangChain / deepagents** (`create_agent`, `create_deep_agent` + `langchain-mcp-adapters`) | **Tout est envoyé** : définitions complètes de tous les outils, à chaque appel (comportement par défaut) |
| **Claude Code**                                                                             | **Chargement à la demande** : seulement les noms au départ, la définition complète quand l'outil sert    |

Avec le même modèle et le même serveur MCP, le coût en contexte change selon le harness. Pour avoir le chargement à la demande dans ton propre agent LangChain, il faut le coder toi-même, par exemple avec un middleware qui filtre les outils ou un outil de recherche qui charge les définitions à la demande.

**Présence ≠ usage :** la progressive disclosure réduit le coût de *présence*, pas le coût d'*usage*. Chaque appel MCP ramène des résultats qui restent dans le contexte, et un skill lu entre entièrement dans le contexte.

**Ils se complètent :** un skill dit souvent *quand et comment* utiliser des outils, y compris des outils MCP. Par exemple, un skill « rapport client » explique la méthode et s'appuie sur un MCP CRM pour récupérer les données.

---
**Un middleware, c'est du code qui s'intercale dans la boucle de l'agent pour l'observer ou la modifier, sans toucher à la boucle elle-même.**

C'est le mécanisme qui transforme `create_agent` (la boucle nue) en harness complet. `create_deep_agent`, c'est essentiellement `create_agent` + une pile de middlewares.

**Où il s'accroche (les hooks) :**

```
before_agent ─→ [ before_model ─→ wrap_model_call(LLM) ─→ after_model ─→ wrap_tool_call(tools) ] ×N ─→ after_agent
                 └──────────────────────────── boucle agent ────────────────────────────┘
```

| Hook                           | Quand                                | Exemple d'usage                                                                   |
| ------------------------------ | ------------------------------------ | --------------------------------------------------------------------------------- |
| `before_agent` / `after_agent` | Une fois, au début / à la fin        | Charger de la mémoire, sauvegarder un résultat                                    |
| `before_model`                 | Avant chaque appel au LLM            | Résumer l'historique s'il est trop long                                           |
| `wrap_model_call`              | **Autour** de l'appel LLM            | Changer de modèle, filtrer les outils envoyés, modifier le prompt, retry/fallback |
| `after_model`                  | Après la réponse du LLM              | Bloquer un tool call pour validation humaine                                      |
| `wrap_tool_call`               | **Autour** de l'exécution d'un outil | Retry, gestion d'erreurs, logs                                                    |

Un middleware peut aussi **ajouter des outils** et **ajouter des champs à l'état** de l'agent (par exemple la todo list).

**Middlewares fournis par LangChain (exemples) :**
- `SummarizationMiddleware` : résume l'historique quand le contexte devient trop long
- `HumanInTheLoopMiddleware` : met l'agent en pause pour valider certains tool calls
- `ModelCallLimitMiddleware` / `ToolCallLimitMiddleware` : limitent le nombre d'appels
- `ModelFallbackMiddleware` : bascule sur un autre modèle en cas d'erreur
- `PIIMiddleware` : masque les données personnelles
- `LLMToolSelectorMiddleware` : un petit LLM choisit les outils pertinents avant l'appel principal. **C'est une réponse au problème des 50 tools MCP.**

**La pile de `create_deep_agent` :**

| Middleware                | Ce qu'il apporte                                      |
| ------------------------- | ----------------------------------------------------- |
| `TodoListMiddleware`      | L'outil `write_todos` (planning)                      |
| `FilesystemMiddleware`    | `ls`, `read_file`, `write_file`, `edit_file`          |
| `SubAgentMiddleware`      | L'outil `task` (sous-agents)                          |
| `SkillsMiddleware`        | Injecte noms + descriptions des skills dans le prompt |
| `SummarizationMiddleware` | Compaction du contexte                                |

**À retenir :** les tools donnent des capacités au LLM, et les middlewares contrôlent **ce que le LLM voit et ce qui se passe autour de lui**. C'est la couche où se fait le *harness engineering*.

Aussi grâce au middleware on peut choisir le modèle le plus adapté pour une tâche etc etc.

---