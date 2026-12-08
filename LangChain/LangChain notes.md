Course link: https://bcglearning.udemy.com/course/langchain/

LCEL => LangChain Expression Language

LangSmith is used for application tracing => Basically seeing important information like "Time to the first token" etc etc; it's basically a dashboard that has a lot of useful information about our model that we ran in LangChain.

When calling the `load_dotenv()` function (`from dotenv import load_dotenv`) all the variables in the .env are loaded and LangChain can make use of them directly; we can also access them by the function os.getenv("OPENAI_API_KEY") for example. So when creating the ChatOpenAI() instance; we don't need to pass in the API key because it already read it; but it needs to be in that format (look above); if not; we need to explicitely put it.
Also LMStudio can mimic OpenAI API; so just use localhost:1234/v1 and it will perfectly work; the API key can be anything unless we setup an authenticated session; then the API key becomes important and we have to put the one we saw in LMStudio.

---
## 1. When the steps are known:

**Prompt template + LLM: a fixed pipeline**
For "summarize this text and give 2 fun facts", the steps are known in advance: fill in the prompt, call the model once, read the answer. No tools are involved, so no decisions are needed.
```python
import truststore
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_ollama import ChatOllama

truststore.inject_into_ssl()
load_dotenv()

llm = ChatOllama(model="qwen3:8b", temperature=0)

template = PromptTemplate.from_template(
    """Given this information about a person:

{information}

Please give me:
1. A short summary (2 sentences)
2. Two interesting facts about them"""
)

chain = template | llm

bio = """Marie Curie (1867-1934) was a Polish-French physicist and chemist who
conducted pioneering research on radioactivity. She was the first woman to win
a Nobel Prize and the only person to win Nobel Prizes in two scientific fields."""

result = chain.invoke({"information": bio})
print(result.content)
```
>Note:
	- We can also use this method which is longer and that was the one given in the video course:
```python
	# Long way: you list the variables yourself
template = PromptTemplate(
    input_variables=["information"],
    template="Given this information about a person:\n\n{information}\n\nGive me a summary and two facts.",
)

# Shortcut: from_template finds the {variables} for you
template = PromptTemplate.from_template(
    "Given this information about a person:\n\n{information}\n\nGive me a summary and two facts."
)
```
Here is what happens:
```
{"information": bio}
   ↓  template     fills {information} → one finished prompt
   ↓  llm          the model reads it and answers
   ↓
AIMessage          a message object, so you read .content for the text
```

Two details:

- **The dictionary key must match the placeholder.** The template has `{information}`, so you invoke with `{"information": ...}`. A mismatch gives you a missing-variable error.
- **`result` is an `AIMessage`, not a string.** That's why you print `result.content`. If you'd rather get a plain string back, add a parser as a third step: `chain = template | llm | StrOutputParser()` (from `langchain_core.output_parsers`). Then `print(result)` works directly.

This is a chain, not an agent. There's one model call, the steps are fixed, and nothing is decided by the model. It's a good first example because you can see exactly what goes in and what comes out.

If you later want the summary and facts as separate fields, you can end the chain with the structured-output method from the start of this conversation: `template | llm.with_structured_output(YourSchema)`. I haven't run this snippet against your setup, so tell me if anything errors.

### 2.`create_agent`: the model chooses the steps
An agent is for tasks where the number and order of steps depend on the question. "What's the price of a laptop after a gold discount?" needs a lookup first and a discount second. For a different question, the model might need one tool, two tools, or none, so you can't hardcode the sequence. See example in the other notes

---
#### ReAct (Reason + Act)
**Definition:** An agent pattern where the LLM loops through reasoning and tool use until it can answer, instead of answering in one shot.

**The loop:**
1. **Thought:** the model reasons about what it needs
2. **Action:** it picks a tool and an input
3. **Observation:** your code runs the tool and returns the result to the model
4. Repeat until **Final Answer**

**Example:**
```
Q: Population of Australia's capital x 2?
Thought: need the capital -> Action: search("capital of Australia") -> Obs: Canberra
Thought: need population -> Action: search("population of Canberra") -> Obs: ~470,000
Thought: multiply -> Action: calculator("470000*2") -> Obs: 940000
Final Answer: ~940,000
```

**Key points:**
- The LLM only generates text. **Your code runs the tools**, appends results, and calls the model again. That orchestration loop is the "agent".
- Grounds answers in real tool output, so fewer hallucinations.
- Writing the "Thought" first makes the model plan, which improves accuracy on multi-step problems.
- The trace is readable, so it's easier to debug.
- Modern versions use **native tool calling** (structured function calls) instead of parsing "Action:" text. Same idea, more reliable.

**Limitations:**
- Each iteration is another LLM call, so it costs more and is slower.
- Can loop forever or pick the wrong tool, so set a **max step limit**.
- Weak or small models (e.g. 8B local) are often bad at tool use.

**One-liner to remember:** _Think, act, observe, repeat._

---
We can call the `invoke()` method on Runnables; agents are runnables; chains also are runnables.. The Runnables have streaming support, batch support and other very useful things.

**Agent loop = ReAct loop = ReAct algorithm**
It's basically a while loop where the agents continues executing until we reach our final goal. 
- Query => Thought => Action via Tools => Observation => Thought... Until we get the final answer
- It can also give the answer right after the thought without needing to call any tool.

---
#### Docstrings
Example in a Python code 
- Following the Google style of Docstrings)
```python
@tool(parse_docstring=True)
def apply_discount(price: float, discount_tier: str) -> float:
    """Apply a discount tier to a price and return the final price.

    Args:
        price: The original price of the product.
        discount_tier: The discount tier to apply (bronze, silver or gold).

    Returns:
        The price after the discount.
    """
	pass
```
- Simple format:
```python
  @tool
def get_product_price(product: str) -> float:
    """Look up the price of a product in the catalog."""
    pass
```
---
Function calling = tool calling

> **Piping Runnables (`a | b | c | d`)**
> 
> - The pipe operator chains Runnables: each step's output becomes the next step's input.
> - LangChain converts some things automatically: a plain function becomes a `RunnableLambda`, and a dict becomes a `RunnableParallel`.
> - **Condition:** each `|` needs at least one side that is already a Runnable. Python evaluates left to right, so if the first two items are both plain functions, you get a `TypeError`. Fix: wrap the first one in `RunnableLambda(...)`, or start the chain with a Runnable.
> - Example: `retriever | format_docs | prompt | llm` works because `retriever` is a Runnable, so `format_docs` gets wrapped automatically.
> - **Streaming:** every Runnable supports `.stream()`. A wrapped plain function waits for its full input, so only the last text-generating step (usually the LLM) streams token by token.

---

> **StrOutputParser**
> 
> - A chat model returns an `AIMessage` object, not plain text. `StrOutputParser()` at the end of a chain extracts the text and returns a plain string. It's the LCEL equivalent of `response.content`.
> - Without it: `chain.invoke(...)` returns an `AIMessage`, so you need `.content`. With it: you get the string directly.
> - Makes streaming simpler: `chain.stream(...)` yields plain text pieces.
> - It's a placeholder for other parsers (JSON, Pydantic, etc.): swap the last step and the rest of the chain stays the same.
> - Limit: anything else in the message (like token counts) is dropped.

---
# Generative UI

**Idea:** the LLM decides **which UI to show** (cards, tables, charts, forms) instead of returning only text.

> Classic chatbot: LLM → text → chat bubble
> Generative UI:   LLM → data + "which component" → real UI element

**Why:** some answers work better as UI than as text: weather → card, flights → clickable list, data → chart, booking → form.

---

## 3 approaches (most controlled → most free)

**1. Tool → component** (most common in production)
The LLM calls a tool, and the frontend renders a pre-built component for that tool.
```
get_weather("Paris") → {"temp": 18} → frontend renders <WeatherCard temp=18 />
```

**2. Structured output → component**
The LLM returns a JSON/Pydantic object that describes the UI, and the frontend maps it to components.
```
{"type": "chart", "title": "Sales", "data": [...]} → frontend renders a chart
```

**3. Generated UI code**
The LLM writes the HTML/React itself (e.g. Claude Artifacts, v0). It's the most flexible, but unpredictable and the generated code needs sandboxing.

| Approach          | LLM produces     | UI defined by | Control | Flexibility |
|-------------------|------------------|---------------|---------|-------------|
| Tool → component  | tool call + data | developer     | high    | low         |
| Structured output | JSON object      | dev + schema  | medium  | medium      |
| Generated code    | HTML/React       | the LLM       | low     | high        |

---

## Key points
- **The LLM chooses, the frontend renders** (approaches 1 and 2).
- **Tool calls are the bridge:** tool name = component, tool result = data.
- **Streaming:** good UIs show components *while* the agent works.
- **Same trade-off as agent vs chain:** more freedom for the LLM means less control.

**Frameworks:** LangGraph Generative UI, Vercel AI SDK, CopilotKit, assistant-ui. In Streamlit, map the results to `st.*` components yourself.

---
## 2. Quand le LLM lit les docstrings

La règle générale : **le LLM ne lit une docstring que si elle est convertie en schéma et envoyée au modèle.** Ça arrive dans trois cas.

| Cas                                                                      | Ce qui est envoyé au LLM                                                                                                                                                               |
| ------------------------------------------------------------------------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Tools** (`@tool`, ou un `BaseTool` comme Tavily)                       | la docstring de la fonction devient la **description de l'outil**, et les arguments deviennent son schéma. Le LLM s'en sert pour décider **quand** appeler l'outil et **avec quoi**.   |
| **Sortie structurée** (`llm.with_structured_output(MaClasse)`)           | la **docstring de la classe** devient la description du schéma, et chaque `Field(description=...)` la description du champ. C'est le cas de `GradeDocuments` et `GradeHallucinations`. |
| **`bind_tools` avec une classe Pydantic** (`llm.bind_tools([MaClasse])`) | pareil : la classe est traitée comme un outil, avec sa docstring comme description. C'est d'ailleurs ce que fait `with_structured_output` en interne avec certains modèles.            |

**Ce que le LLM ne lit pas :**
- la docstring d'un **nœud LangGraph** (`retrieve`, `grade_documents`, `generate`...) ;
- la docstring du **state** (`GraphState`), même si c'est un `BaseModel` ;
- les docstrings de tes fonctions utilitaires (`format_docs`, `decide_to_generate`...) ;
- les commentaires `#`, quels qu'ils soient.
---
## llms.txt vs llms-full.txt

**llms.txt**

- Fichier Markdown à la racine du site (`/llms.txt`), proposé par Jeremy Howard (Answer.AI) fin 2024.
- Contient un titre, un court résumé, puis des listes de liens (avec une brève description) vers les pages importantes, souvent en version `.md`.
- Sert de "plan du site" pour un LLM ou un agent : il lit l'index, puis va chercher uniquement les pages utiles. Ça convient bien aux agents qui naviguent à la demande, par exemple dans un IDE ou un assistant de code.

**llms-full.txt**

- Concatène tout le contenu de la documentation dans un seul fichier, sans avoir à suivre de liens.
- Les cas d'usage que tu cites sont les bons : le coller dans un modèle à grand context window, le chunker pour du RAG avec un vector store, ou le charger avec du context caching pour réduire coût et latence sur des requêtes répétées.

**Nuances à ajouter**

- **Taille** : `llms-full.txt` peut dépasser plusieurs centaines de milliers de tokens pour une grosse doc, donc il ne rentre pas dans tous les modèles. Pour le RAG, il faut le découper intelligemment, par exemple par section ou par heading.
- **Fraîcheur** : le contenu doit être régénéré à chaque mise à jour de la doc, sinon il devient obsolète.
- **Statut** : ce ne sont pas des standards officiels (pas de RFC, pas de norme W3C). `llms.txt` est une proposition communautaire adoptée par un certain nombre d'éditeurs de docs (Anthropic, Cloudflare, Vercel, Mintlify, etc.). `llms-full.txt` est plus une convention de fait, popularisée notamment par Mintlify. Surtout, les gros fournisseurs de LLM n'ont pas confirmé que leurs crawlers les utilisent automatiquement. L'usage réel se fait surtout côté développeurs et agents qu'on configure soi-même.
---
Le context caching, c'est stocker le calcul déjà fait sur la partie fixe d'un prompt (par exemple ton `llms-full.txt`) pour ne pas la retraiter à chaque requête.

- **Principe** : le fournisseur garde en mémoire le traitement du préfixe, et ne traite que la nouvelle partie (ta question).
- **Condition** : le préfixe doit être strictement identique, donc contenu stable en premier, question à la fin.
- **Gain** : moins cher et plus rapide, mais réponse et qualité identiques.
- **Limites** : cache temporaire (expire après un délai), et le contenu doit toujours tenir dans la context window.
----
## L'essentiel

**mcpdoc** = **une table des matières + un téléchargeur.**
Le LLM lit la liste des titres de pages (`llms.txt`), **devine** quelle page ouvrir, puis la télécharge **en entier**. Il n'y a pas de recherche.

**Docs by LangChain** (`docs.langchain.com/mcp`) = **un moteur de recherche.**
Le LLM envoie une **question**, et le serveur renvoie **les passages les plus pertinents** (des extraits de sections, avec leur lien), trouvés dans un index préparé à l'avance.

## Pourquoi la recherche dans le contenu est possible

Parce que **le serveur a fait l'équivalent de ton `ingestion.py` à l'avance** :
1. **Découpage** : toute la doc est coupée en morceaux, par section.
2. **Indexation** : chaque morceau est indexé, par embeddings ou mots-clés.
3. **Recherche** : à chaque question, le serveur cherche les morceaux les plus proches, comme ton `retriever.invoke(question)`.

**C'est un RAG, hébergé par LangChain et exposé sous forme d'outil MCP.**

## Le parallèle avec ton projet

| Étape              | Ton CRAG                     | Docs by LangChain                  | mcpdoc                            |
| ------------------ | ---------------------------- | ---------------------------------- | --------------------------------- |
| Préparation        | `ingestion.py` → Chroma      | index de toute la doc              | ❌ rien                            |
| Recherche          | `retriever.invoke(question)` | `search_docs_by_lang_chain(query)` | ❌ le LLM lit les titres et devine |
| Ce qui est renvoyé | 4 chunks                     | ~10 extraits avec leur lien        | une page entière                  |

## À retenir en une phrase

> **mcpdoc fait choisir la page au LLM. Le serveur officiel fait trouver les bons passages par un moteur de recherche. C'est la même logique que ton retriever.**
cau
