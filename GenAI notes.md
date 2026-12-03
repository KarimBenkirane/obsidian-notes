FastAPI authentication in detail to do !!

Without MCP, engineers can create individual integrations for each service using custom API calls. 
With MCP, these integrations can expose their capabilities through a common protocol. 
**The analogy: MCP is like USB-C for AI tools** 
USB-C defines a standardized way for compatible devices to connect. 
MCP aims to provide a standardized way for AI applications to discover and interact with external capabilities. 
But there's a crucial distinction: 
MCP does not make decisions, manage the agent loop, or perform model inference. 
It standardizes communication between the application and external systems. 
REST is a standardized style for exposing backend APIs. MCP is a protocol designed for exposing tools and other capabilities to AI applications.
One MCP Client cannot talk to multiple MCP Servers; if we want to connect to multiple MCP Servers, we would need multiple MCP Clients as well.
When we say MCP (Model Context Protocol) uses **stdio** (Standard Input/Output), it means ==**your AI app launches the MCP server in the background on your own computer and talks to it by passing text directly through the program's input and output pipes**
, rather than over the internet or a local network port==.
Also MCP is a Protocol!
In the classical LangChain workflow we are running the tasks inside the App itself; but when using MCP the execution is done inside the MCP Server, so this decoupling is very useful.
MCP Servers can be local or on the cloud


**For MCP connection:**
- Direct integration: 
- Harness → Python tool → Banking REST API
- MCP integration: 
- Harness → MCP client → MCP server → Banking REST API


So MCP is not mandatory? if we decide to include the MCP client and MCP server, what's the benefit of it? If I understand correctly the functions like get_account_balance for example are MCP calls? Not direct REST API calls that the AI can make? 
If it's not mandatory, how can the AI make the call in another way?


Tokens ?


Context Window? Is it the same for the whole app or do we allocate one for each user that uses our chatbot?
What should we store in the database? The vector one vs the sql one (do we even need one? The banking API has its own SQL database I guess)


How can we secure the LLM output and not having it invent data (like transactions, amount of money in balance etc…) 
=> First way is probably by telling it directly in the prompt, but it’s not sufficient 
=> Other way is I guess not giving it access to API endpoints where it can have control? 
=> This chatbot should not be replacing a human in its activities; we should not give it the ability to send money or anything like that (am I right?)


An embedding model could convert that sentence into a vector, conceptually like: [0.12, -0.45, 0.83, 0.27, ...] 
Real embeddings often have hundreds or thousands of dimensions. 
The point is that these numbers encode patterns that help a system compare semantic similarity. 
**What does a vector database do?** 
A vector database stores these numerical representations and allows you to search for vectors that are close to one another. 
For a web developer, the easiest comparison is: 
Traditional SQL search: Find rows matching structured conditions or text patterns. 
Vector search: Find records whose embeddings are semantically similar to a query embedding. 
pgvector is a PostgreSQL extension that lets you store, index, and compare embeddings inside PostgreSQL, without introducing an entirely new database system.


RAG means Retrieval-Augmented Generation. 
It's an architecture where your application retrieves relevant information and provides it to the LLM so that the model can answer using that information. 
For your bank, imagine there are hundreds of policy documents: 
Current account fees; International transfer conditions, Credit card policies; Mortgage product information; Customer support procedures.
Rather than stuffing every document into the prompt, the application searches for relevant passages.
  

A harness is the software that orchestrates model calls, tool execution, context management, and execution controls. 
What’s the example of a harness we can use? 


LangChain vs LangGraph => Are they used for harness mostly? Especially for our project? Either way we will be using Harness? Can I get an example of how this harness looks like? Does LangChain make it easier to write Harness? What instructions does it contain for example?
  

**Session vs JWT: Junior-Friendly Notes**

**1. The one idea to remember**
After login, the server needs a way to recognize you on every request. There are two approaches:
- **Session:** the server **remembers you**. You carry a meaningless ID, like a coat-check ticket.
- **JWT:** you carry **proof of who you are**, signed by the server. The server remembers nothing.
Where the credential is _stored_ (cookie or localStorage) is a separate choice. JWT is a token format. A cookie is a storage place.

**2. Cookies basics**
**Set-Cookie** is not a command. It's a text header in the server's response:
Set-Cookie: sessionId=abc123; HttpOnly; Secure; Max-Age=3600
When the browser sees it, it saves the cookie and automatically adds Cookie: sessionId=abc123 to every later request to that site. Your JavaScript does nothing.
The attributes you'll see most:
- HttpOnly: JS can't read it (protects against XSS theft)
- Secure: only sent over HTTPS
- SameSite: limits cross-site sending (protects against CSRF)
- Max-Age / Expires: how long the browser keeps it

**3. Sessions**
1. You log in.
2. The server stores abc123 → user 42 (in Redis, a DB, or memory).
3. It sends Set-Cookie: sessionId=abc123.
4. On every request the browser sends the cookie, and the server looks up the ID.
**Pros:** you can revoke instantly (delete the record), which gives you "sign out of all devices".  
**Cons:** a lookup on every request, and shared storage if you run multiple servers.
**Two lifetimes, and both must be valid:**
- **Cookie lifetime:** how long the browser keeps the ID.
- **Server lifetime:** how long the record exists. You can't see this in DevTools.
If either one is gone, you're logged out.
The server side often has:
- **Idle timeout:** dies after X minutes of no activity, and every request resets the timer.
- **Absolute timeout:** dies X days after creation, no matter what.

**4. JWT**
A JWT looks like header.payload.signature.
- **Payload:** readable by anyone (it's just base64), so never put secrets in it.
- **Signature:** proves nobody edited it. The server checks it on every request, with no lookup.
- **Expiry:** stored inside the token as exp.
**Signing** needs an algorithm plus a key:
- **Symmetric (HS256):** one secret string, kept on the server (usually in .env). Make it long and random.
- **Asymmetric (RS256):** a private key signs, a public key verifies.
**Pros:** no lookup, scales easily.  
**Cons:** hard to revoke. A stolen JWT works until it expires.

**5. Where a JWT lives and who sends it**

|                       |                                |                               |
| --------------------- | ------------------------------ | ----------------------------- |
| **Stored in**         | **Who sends it**               | **How**                       |
| localStorage / memory | **Your JS code**               | Authorization: Bearer <token> |
| Cookie                | **The browser**, automatically | Cookie: token=<jwt>           |

The browser never knows about Authorization: Bearer. Your app code adds it.
If the JWT is in a cookie, the browser just sends it, and the **backend** must be written to look there instead of the Authorization header. Verification afterwards is identical either way.

**6. Refresh tokens**
**Problem:** JWTs can't be revoked, so they should be short-lived. But logging in every 10 minutes is awful.
**Solution: two tokens**
- **Access token:** a short-lived JWT (about 5–15 min), sent on every API call.
- **Refresh token:** long-lived, used **only** to get a new access token.
When the access token expires, the app silently calls /refresh and gets a new one. The user notices nothing.
**"Isn't a stolen refresh token worse?"** Yes, it's more powerful. But it's protected better:
- It's sent rarely, to one endpoint only.
- It's usually in an HttpOnly cookie.
- The server stores it, so it can be revoked.
- **Rotation:** each one is single-use. If an old one is reused, the server assumes theft and revokes everything.
Mental model: a refresh token is basically a session ID. The pattern mixes sessions (rarely used, revocable) with JWTs (used constantly, cheap).

**7. Why you stay logged in for months**
Nothing magical:
- The cookie has a long expiry (for example a year).
- The server record still exists. Often it's **extended on every use** ("sliding"), so regular use means it never expires.
- It's safe enough because the server can revoke it, runs checks for new devices or locations, and asks for your password again on sensitive actions.
You still get logged out if the cookie expired unused, the server revoked the session, you cleared cookies, or the login looked suspicious.

**8. What clearing cookies and site data does**
- It removes what _your browser_ holds, so you're logged out in both models.
- It does **not** revoke anything on the server. A copied cookie or JWT still works until it expires or is revoked.
- **What you clear matters.** JWT in localStorage but you only clear cookies? You may stay logged in.
- Being logged out tells you **nothing** about which method a site uses.

**9. Security trade-off**
- **HttpOnly cookie:** JS can't steal it (good against XSS), but the browser sends it automatically, so you need CSRF protection.
- **localStorage token:** any script on the page can read it (bad against XSS), but it's not sent automatically, so CSRF isn't an issue.
- A common compromise: access token in memory plus refresh token in an HttpOnly cookie.

**10. Quick comparison**

|                   |                  |                                       |
| ----------------- | ---------------- | ------------------------------------- |
|                   | **Session**      | **JWT**                               |
| Where state lives | Server           | In the token                          |
| Per-request work  | Look up the ID   | Verify the signature                  |
| Revoking          | Easy             | Hard                                  |
| Usually sent by   | Browser (cookie) | Your JS (Bearer), or browser (cookie) |

**11. How to test a site yourself**
1. Log in and open DevTools (F12).
2. **Application → Cookies:** a short random value is probably a session ID, and a value starting with eyJ is a JWT. Check HttpOnly and Expires.
3. **Application → Local Storage:** look for token or access_token.
4. **Network → click a request → Request Headers:** Authorization: Bearer ... means JS attaches a token. Only Cookie: means cookie-based.
5. **Experiment:** delete only cookies and reload, then log in again and delete only localStorage and reload. See which one logs you out.
6. Decode a JWT in the browser console, not on a website, since it's a live credential: JSON.parse(atob(token.split(".")[1].replace(/-/g, "+").replace(/_/g, "/")))
**Practice targets:** DVWA (sessions) and OWASP Juice Shop (JWT), both run locally with Docker. For real sites, try GitHub (probably cookie sessions) and Reddit (possibly JWTs in cookies), and treat my guesses as hypotheses your DevTools will confirm or correct.

**12. If you remember only five things**
1. Session = server remembers you. JWT = you carry signed proof.
2. Cookies are sent by the **browser** automatically. Bearer headers are added by **your JS**.
3. Sessions have two lifetimes, cookie and server, and both must be valid.
4. JWTs are hard to revoke, so use short-lived access tokens plus a refresh token.
5. Getting logged out after clearing data doesn't tell you which method is used. Inspect the cookies, storage, and headers.

|                |                                                   |
| -------------- | ------------------------------------------------- |
| **Mode**       | **Ce qu'on donne au modèle**                      |
| Supervisé      | Entrée + bonne réponse                            |
| Non supervisé  | Entrée seule                                      |
| Auto-supervisé | Entrée seule, mais la cible est tirée des données |
| Semi-supervisé | Un peu d'étiquettes + beaucoup de données brutes  |
| Renforcement   | Une note sur ce qu'il a produit                   |


Le **fine-tuning** consiste à reprendre un modèle déjà pré-entraîné et à poursuivre son entraînement sur un jeu de données plus petit et spécifique (le plus souvent en supervisé, avec des paires entrée → sortie attendue), ce qui modifie ses poids pour l'adapter à une tâche, un domaine ou un style précis.