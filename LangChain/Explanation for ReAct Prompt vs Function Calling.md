You asked a good question, and the confusion is mostly my fault: I brought in JSON schemas before explaining why they exist. Here's the whole picture from the beginning.

## The problem the whole section solves

A language model can only produce **text**. It can't look up a price or run a function. But you want it to answer "What's the price of a laptop after a gold discount?" using your real data.

So the real question is: **how does the model tell your code "please run this function with these inputs"?** The course shows you three answers, in order. That's the order the author chose.

## Step 1: Ask in plain text (the ReAct prompt)

You told the model, in the prompt, to write its requests in a fixed text format, and your code read that text with regex:

```
Thought: I need the price first.
Action: get_product_price
Action Input: laptop
```

This works, but you saw how fragile it is. The model wrote JSON when you expected commas, and wrote "Final Answer" with different capitalization than your regex. You're depending on a model to follow a text format perfectly, and small models don't always.

**Why the author made you do this first:** so you feel the pain. The video you pasted says exactly this: ReAct was the motivation for function calling.

## Step 2: Function calling (the video you pasted)

Model providers noticed everyone was struggling with step 1, so they built a **dedicated place in the model's reply just for tool requests**. The model was trained to use it.

Compare what comes back:

```
ReAct:            content = "Thought... Action: apply_discount\nAction Input: 1299.99, gold"
                  (a sentence you have to pick apart yourself)

Function calling: tool_calls = [{"name": "apply_discount",
                                 "args": {"price": 1299.99, "discount_tier": "gold"}}]
                  (already organized: a name, plus inputs with the right types)
```

That's all "structured" means: **the answer comes organized into fields instead of as a sentence.** No regex needed, since the name and inputs are already separated.

The model can only use this if it knows what tools exist, so you send it a short description of each tool: its name, what it does, and what inputs it takes. People call that description a "schema." You can forget that word: **it's just the tool's description card.** In your earlier script, you wrote the cards by hand. That's what `tools_for_llm` was.

## Step 3: LangChain does it for you

Writing those description cards by hand is tedious and error-prone (remember the `"type": {"type": "number"}` typo). So LangChain's `@tool` decorator **builds the card from your function**: the name from `def`, the input types from your type hints, and the description from your docstring. That's why the docstring matters: it's what the model reads to decide when to use the tool. And `bind_tools` hands those cards to the model.

## The part that didn't change: the loop

All three steps use the same loop:

```
ask the model
  → did it request a tool?  yes → run it, give the result back, ask again
                            no  → that's the final answer
```

Writing that loop yourself is `run_agent`. `create_agent` is the same loop, already written.

## So what was the goal, and what's the output?

The goal of this section is to build an **agent**: a model, some tools, and that loop. The output is the final answer, which you got in your last run:

```
Final Answer: The price of the laptop after applying the gold discount is $1000.99.
```

The author's path is: _manual and fragile_ (ReAct), then _the standard way_ (function calling), then _the convenient way_ (`@tool`, `create_agent`). Each step fixes a problem with the previous one.

## How this connects to what we did at the start

Your very first script had `AgentResponse` with `answer` and `sources`. That's the same "organized fields" idea, but for the **final answer** instead of for tool requests. The video mentions it as the second use of function calling: tools on one side, structured results on the other.

## Three things to remember

1. The model only writes text. A "tool call" is the model asking your code to run something.
2. ReAct asks for that in text, which is fragile. Function calling gives it a dedicated slot, which is much more reliable.
3. `@tool` turns your function plus its docstring into the description the model reads.

---
# Three ways to build the same agent

Same job each time: _"What's the price of a laptop after a gold discount?"_ The loop is always the same cycle: ask the model, run the tool it requests, send the result back, and repeat until it answers without requesting a tool. What differs is who writes that cycle and how the tool request is formatted.

## The tools

**ReAct: plain functions.** Descriptions are pasted into the prompt as text.

```python
def get_product_price(product: str) -> float:
    """Look up the price of a product in the catalog."""
    return {"laptop": 1299.99, "headphones": 149.95}.get(product, 0.0)

def apply_discount(price: float, discount_tier: str) -> float:
    """Apply a discount tier (bronze, silver, gold) to a price."""
    price = float(price)  # needed: the regex gives us strings
    return round(price * (1 - {"bronze": 5, "silver": 12, "gold": 23}.get(discount_tier, 0) / 100), 2)

tools = {"get_product_price": get_product_price, "apply_discount": apply_discount}
```

**Function calling and `create_agent`: the same functions with `@tool`.** LangChain builds the description the model reads from the type hints and docstring.

```python
from langchain.tools import tool

@tool
def get_product_price(product: str) -> float:
    """Look up the price of a product in the catalog."""
    return {"laptop": 1299.99, "headphones": 149.95}.get(product, 0.0)

@tool
def apply_discount(price: float, discount_tier: str) -> float:
    """Apply a discount tier (bronze, silver, gold) to a price."""
    return round(price * (1 - {"bronze": 5, "silver": 12, "gold": 23}.get(discount_tier, 0) / 100), 2)

tools = [get_product_price, apply_discount]
```

## Method 1: ReAct loop (text in, text out)

The model writes its request as plain text, and your regex reads it.

```python
import re
import ollama

def run_react(question):
    scratchpad = ""                                    # history = one growing string
    for _ in range(10):
        response = ollama.chat(
            model="qwen3:8b",
            messages=[{"role": "user", "content": REACT_PROMPT.format(question=question) + scratchpad}],
            options={"stop": ["\nObservation"], "temperature": 0},
        )
        output = response.message.content

        if "Final Answer:" in output:                              # 1. done?
            return output.split("Final Answer:")[-1].strip()

        action = re.search(r"Action:\s*(.+)", output)              # 2. dig the request out of text
        action_input = re.search(r"Action Input:\s*(.+)", output)
        if not action or not action_input:
            return None                                            # the model broke the format

        args = [x.strip() for x in action_input.group(1).split(",")]
        observation = tools[action.group(1).strip()](*args)        # 3. run it (args are strings)

        scratchpad += f"{output}\nObservation: {observation}\nThought:"   # 4. feed the result back
```

## Method 2: function calling with a manual loop

The request arrives in its own field (`tool_calls`), already split into a name and typed arguments.

```python
from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage, ToolMessage

llm_with_tools = init_chat_model("ollama:qwen3:8b", temperature=0).bind_tools(tools)
tools_dict = {t.name: t for t in tools}

def run_function_calling(question):
    messages = [HumanMessage(question)]                # history = list of message objects
    for _ in range(10):
        ai_message = llm_with_tools.invoke(messages)
        messages.append(ai_message)

        if not ai_message.tool_calls:                  # 1. done?
            return ai_message.content

        for call in ai_message.tool_calls:             # 2. request is already organized
            result = tools_dict[call["name"]].invoke(call["args"])   # 3. run it (real types)
            messages.append(ToolMessage(content=str(result), tool_call_id=call["id"]))  # 4. feed back
```

## Method 3: `create_agent` (no loop to write)

It does everything Method 2 does, internally.

```python
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage

agent = create_agent(
    model=init_chat_model("ollama:qwen3:8b", temperature=0),
    tools=tools,
    system_prompt="You are a shopping assistant. Never guess prices: always use the tools.",
)

result = agent.invoke({"messages": [HumanMessage("What is the price of a laptop after a gold discount?")]})
print(result["messages"][-1].content)
```

## What the model returns at the discount step

```
ReAct:
  content: "Thought: Now I apply the discount.\nAction: apply_discount\nAction Input: 1299.99, gold"
  → a sentence your code has to pick apart

Function calling (Methods 2 and 3):
  content:    ""
  tool_calls: [{"name": "apply_discount", "args": {"price": 1299.99, "discount_tier": "gold"}, "id": "..."}]
  → already split into a name and typed inputs
```

## Side by side

||1. ReAct|2. Function calling, manual loop|3. `create_agent`|
|---|---|---|---|
|Tool descriptions|Pasted into the prompt (`inspect`)|Built by `@tool`, sent with `bind_tools`|Built by `@tool`, handled for you|
|Model's tool request|Plain text in `content`|Structured `tool_calls` field|Structured `tool_calls` field|
|Parsing|Your regex|None|None|
|The loop|You write it|You write it|Built in|
|Argument types|Strings (needs `float(price)`)|Correct types|Correct types|
|History|One growing string|List of messages|List of messages|
|Typical failures|Format drift (JSON instead of commas, `Final Answer` casing)|Model chooses badly|Model chooses badly|
|Roughly how much code|~100 lines|~40 lines|~20 lines|

## Takeaways

- **ReAct to function calling** fixes the _format_ problem. Parsing text was the source of every bug in the ReAct script.
- **Manual loop to `create_agent`** removes the loop code. You trade control for convenience.
- None of them fixes the model's _judgment_. A model can still skip a tool or stop too early, so keep strict prompts and an iteration limit.
- With Ollama, `create_agent` doesn't guarantee structured final output (`response_format`), because Ollama can't force the last tool call. Use `llm.with_structured_output(...)` as a separate step after the agent finishes.