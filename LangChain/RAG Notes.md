RAG (Retrieval-Augmented Generation): we take our original prompt; we **augment** it with some context and it will be able to answer the original query when it has the correct context.

In order for us to give the LLM more context we can either:
- Paste the whole context into the prompt: And it might work, but we might face some issues like hitting the input tokens limit; and it can be the case when pasting very large documents or books etc.
- Splitting the data into chunks, store them as embeddings, and we find the relevant ones only so we don't fill in the input context for nothing; then send those chunks to the model in order to answer the question.

The transformation of text into embedding chunks are done via en Embedding model, where we take our input objects (like text for example) and we get output vectors that can be represented in the vector/embedding space (where the distance between vectors also has a meaning => If the sentences are close to each other, the distance between them in the space will be small (and the language also doesn't matter; the meaning is what matters)). We do not care about how does the Embedding model does the work. We can view it as a black box for now.

The vector database is what stores those embedding and vectors; the goal is that we try to convert our question into an embedding; and the way we find the relevant embeddings is basically by seeing which ones are the closest to our embedding in the vector space.
![[Vector_Space.png|361]]

*Note*: Our question is represented by the orange square.
### Does chunking help?

Yes, but only if you do something sensible with the chunks. Splitting a document and then sending all the chunks to the model in one call changes nothing, because the total is the same. Chunking is the first step of two common techniques:

**1. Retrieval (RAG).** This is the standard approach for question answering over documents.

```
split the document into chunks → store them (usually as embeddings)
→ for each question, find the 3-5 most relevant chunks
→ send only those chunks to the model
```

The model never sees the whole document, only the parts that matter for that question, so the input stays small. This is almost certainly what your course is heading toward, since LangChain has a lot of tooling for it.

---
## The RAG Pipeline

![[RAG_Pipeline.png|510]]

---
## Dense vectors vs Sparse vectors

***Dense vectors** are lists of numbers (for example 1024 of them) where every position holds a value. Together they capture the _meaning_ of a text, so texts with similar meanings end up close together in the vector space, even if they share no words. Embedding models like the one in your ingestion script produce dense vectors.

**Sparse vectors** are very long lists that are mostly zeros. Each position stands for a specific word (or term), and the value is non-zero only where that word appears in the text. They capture _which words are present_, which makes them good for exact keyword matching, such as names, product codes or rare terms.

---
For Text Splitting it's corresponding to the Data Splitting step on the RAG Pipeline. It allows us to split the Data into multiple chunks; some formats have their own splitting method (Markdown, HTML, code, JSON), and these are more structure-aware than the plain-text splitters, which just cut on separators like paragraph breaks.

file → UnstructuredLoader → Documents → CharacterTextSplitter → chunks

---
What we did in the RAG course was the similarity search.

> - **Chunk vs. embedding vs. vector:** A chunk is text. Its embedding (also called its vector) is a list of numbers, and each chunk gives exactly one. The vector is used to find the chunk, and the text is what comes back.
> - **The question is not split:** Unlike documents, a question isn't chunked. It's embedded whole as one vector, however long it is. A very long or multi-topic question gives a blurry vector, so shorten or rewrite it before retrieval.
> - **Same number of values:** The embedding model fixes the vector length (384 in the lesson, 1024 for `qwen3-embedding:0.6b`). Chunks and questions get the same count from the same model, which is what lets them be compared.
> - **Chunks and questions must be embedded by the same model.** That gives both vectors the same number of values (e.g. 1024), which is what lets them be compared position by position. A different model would give a different length, or numbers that mean something else.

**Search results: `similarity_search` vs `similarity_search_with_score`**
Both embed the question, compare it with the stored vectors, and return the top k closest chunks, sorted from best match to worst. `k` sets the number of results (e.g. `k=3` returns 3). If you don't pass `k`, the store uses a default (often 4, check your store). The stored vectors are not returned, and neither are the other chunks

|              | `similarity_search(query, k=3)`                                  | `similarity_search_with_score(query, k=3)`          |
| ------------ | ---------------------------------------------------------------- | --------------------------------------------------- |
| Returns      | A list of `Document` objects                                     | A list of `(Document, score)` pairs                 |
| Item example | `doc`                                                            | `doc, score = results[0]`                           |
| Gives you    | The chunk's text (`page_content`) and metadata                   | The same, plus how close each chunk is              |
| Use it when  | You just need the matching chunks (e.g. to build the RAG prompt) | You want to see or filter by how good each match is |
**Score direction depends on the store:**
- Similarity (e.g. cosine): higher means closer.
- Distance (e.g. FAISS): lower means closer.
Check which one your store returns before interpreting the numbers.

# Gotta see the difference between RecursiveCharacterTextSplitter and CharacterTextSplitter !!!!

The model embedding length (also called dimension) must also match the length that we will be putting into the vector store (1024 for me for the qwen3-embedding:0.6b model). We specify this value inside the create_index() method at the very beginning

For the top k elements there are 2 methods:
```python
    retrieved_docs = vectorstore.as_retriever().invoke(query, k=4) # One method where we pass in the k inside the invoke() method (The invoke() method returns a list of Document)
	vectorstore.as_retriever(search_kwargs={"k": 4})   # Another method (We didn't call the invoke() method here; so the output is VectorStoreRetriever)
```
> The retriever is useful for LangChain chains; because the retriever is also a Runnable! But in this exact case we kinda don't use it for this purpose because we directly call the invoke() method on it.
> Also note that the as_retriever() function renders well on LangSmith compared to the similarity_search function!!!

# LangChain `@tool`: `response_format`

## The idea in one line
When a tool runs, LangChain wraps its return value in a `ToolMessage` and sends it back to the LLM.
`response_format` decides **what the LLM sees** and **what stays hidden for my code**.

---

## 1. `response_format="content"` (default)

- The function returns **one value**, which becomes `ToolMessage.content`.
- The **LLM sees all of it**.
- Nothing extra is kept for my code.

```python
from langchain_core.tools import tool

@tool  # same as @tool(response_format="content")
def get_weather(city: str) -> str:
    """Get the current weather for a city."""
    return f"It is 18°C and sunny in {city}."
```

Resulting message:
```
ToolMessage(content="It is 18°C and sunny in Paris.", artifact=None)
```

✅ Use when the output is just text the model needs.
❌ Problem: if I return rich objects (Documents, DataFrames…), they get turned into a string,
   the model sees an ugly repr, and the original objects are lost.

---

## 2. `response_format="content_and_artifact"`

- The function must return a **tuple `(content, artifact)`**.
- `content` goes to `ToolMessage.content`. The **LLM reads this**, so make it clean text.
- `artifact` goes to `ToolMessage.artifact`. It is **never sent to the LLM**.
  It stays attached to the message so my app can use it (UI, logging, citations…).

Mental model:
> **content = what I tell the model**
> **artifact = what I keep in my pocket**

---
The `create_agent()`function runs LangGraph under the hood.

---
That line combines three Python features. Taking it from the inside out:

### 1. `getattr(doc, "metadata", None)`
This is a safe way to read `doc.metadata`. If `doc` has no `metadata` attribute, you get `None` instead of an `AttributeError`.

```python
doc.metadata                      # crashes if the attribute doesn't exist
getattr(doc, "metadata", None)    # returns None instead
```

### 2. `... or {}`
`or` returns the left value if it's truthy, otherwise the right value. A missing (`None`) or empty metadata therefore becomes `{}`.

```python
None or {}            # {}
{} or {}              # {}
{"source": "x"} or {} # {"source": "x"}
```

### 3. `meta := ...`, the walrus operator (Python 3.8+)
`:=` **assigns and returns the value in the same expression**. This lets you assign inside an `if` or a comprehension, where a normal `=` isn't allowed.

```python
# Without walrus
meta = getattr(doc, "metadata", None) or {}
if meta is not None:
    ...

# With walrus: same thing on one line
if (meta := getattr(doc, "metadata", None) or {}) is not None:
    ...
```

The parentheses are required. Without them, Python would evaluate `... is not None` first and assign the resulting boolean to `meta`.

### Translated into plain English
> "Read `doc.metadata` if it exists. Use `{}` if it's missing or empty. Store the result in `meta`. Then check that `meta` isn't `None`."

### The catch: the check is pointless
Because of `or {}`, `meta` is **always** a dict and can never be `None`. So `is not None` is always `True`, and the `if` never filters anything out. The line does the same as:

```python
meta = getattr(doc, "metadata", None) or {}
```

This kind of code is typical of AI-generated or over-defensive code: three layers of safety where one is enough. Since `doc` comes from your Pinecone retriever, it is always a `Document`. A `Document` always has a `.metadata` dict, which defaults to `{}`. In your project you could simply write:

```python
doc.metadata.get("source", "Unknown")
```

If you paste the surrounding lines (it looks like part of a comprehension), I can show you a simplified version.

---
## RAG Architectures

![[RAG_Architectures.png|579]]
[Link to the full article](https://docs.langchain.com/oss/python/deepagents/retrieval)

Most production systems use the Hybrid approach and is what is recommended.

---
## Text Splitting
## The goal
You have a long text, and you need **pieces of at most `chunk_size` characters**, because each piece gets turned into one embedding. The splitter wants pieces that are:
1. **not too big** (at most `chunk_size`), and
2. **cut in natural places** (between paragraphs rather than in the middle of a word).

## An analogy: packing a move
You have to pack your stuff into **boxes of a fixed size**.

1. **First, you sort your stuff by room** (paragraphs).
2. **If one room's stuff doesn't fit in a box**, you sort that room by shelf (lines).
3. **If one shelf still doesn't fit**, you take the items out one by one (words).
4. **If a single item is bigger than a box**, you have no choice: you take it apart (characters).
5. **Finally, you fill each box as full as you can.** If two small rooms fit in one box together, you put them in the same box. That's the **merging**.

## The steps, one at a time

Each step does two things: **cut**, then **glue back together**.

### Step 1: cut on paragraphs (`"\n\n"`)
```
text = "I love cats.\n\nDogs are nice too.\n\nBirds can fly very high in the sky."
```
Cut at every blank line:
```
piece A: "I love cats."                          (12 characters)
piece B: "Dogs are nice too."                    (18 characters)
piece C: "Birds can fly very high in the sky."   (35 characters)
```

### Step 2: glue small pieces together (the merging)
**Merging means putting neighbouring pieces back into the same chunk, as long as the total stays ≤ `chunk_size`.** This avoids ending up with lots of tiny chunks.

**With `chunk_size=40`** (real output):
```
'I love cats.\n\nDogs are nice too.'   32  ← A + B glued together (12 + 2 + 18 = 32 ≤ 40 ✅)
'Birds can fly very high in the sky.'  35  ← C alone (32 + 35 is too big to glue on)
```
Every piece already fits, so nothing more happens. Done.

### Step 3: a piece is too big → cut it smaller
**With `chunk_size=20`**, piece C (35 characters) **doesn't fit**. The splitter tries the next separator, `"\n"`. There's no line break in C, so it moves on to `" "` (**spaces**) and cuts C into words:
```
"Birds" "can" "fly" "very" "high" "in" "the" "sky."
```
Then it **glues the words back** until the next one wouldn't fit:
```
"Birds can fly very"   18  ← adding " high" would make 23 > 20, so this chunk stops here
"high in the sky."     16  ← the next chunk starts
```

Real output for the whole text with `chunk_size=20`:
```
1 'I love cats.'          12
2 'Dogs are nice too.'    18
3 'Birds can fly very'    18
4 'high in the sky.'      16
```
A and B stay **separate** this time, because 12 + 2 + 18 = 32 > 20.

### Step 4: a single word is too big → cut into characters (`""`)
Sometimes even **one word** is longer than `chunk_size`, for example a URL. It contains no spaces, so the splitter cuts **between letters**. Real output with `chunk_size=10`:
```
"Go https://docs.langchain.com now"
→ 'Go'
  'https://d'
  'ocs.langch'
  'ain.com'
  'now'
```
It's ugly, because the URL is cut in the middle, but it's the **last resort** that ensures no chunk is ever too big.

## The whole algorithm in four lines
```
1. Cut the text with the biggest separator ("\n\n").
2. Any piece that's still too big → cut that piece with the next separator ("\n", then " ", then "").
3. Glue neighbouring small pieces back together, as long as they fit in chunk_size.
4. The result is chunks that are as big as possible, never too big, and cut in the most natural place available.
```
It's called "**recursive**" because step 2 repeats with smaller and smaller separators, **only on the pieces that are still too big**.

## Bonus: `chunk_overlap`
Overlap means **repeating a bit of the end of one chunk at the start of the next**, so an idea cut at the boundary isn't lost. Real output with `chunk_size=20, chunk_overlap=8`:
```
'Birds can fly very'
'very high in the'      ← "very" repeated from the previous chunk
'in the sky.'           ← "in the" repeated
```