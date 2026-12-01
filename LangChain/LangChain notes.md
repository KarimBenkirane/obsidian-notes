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