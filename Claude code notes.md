Use the /init to explore the project at first and for Claude to generate a CLAUDE.md file.
Plan mode to plan and see what changes will apply before tackling the code.
Be specific in your prompts
Run a subagent to review the code before commiting or by using /code-review command
Commit and push

Context management:
=> When working on a feature and the context window got full. Its better to compact and continue until the feature is done. Once the feature is done and we want to add a new feature, it’s best to add /clear to start a new chat fresh not to be biased by old information.
If there are some things that Claude needs to remember, put them in the CLAUDE.md file so that any new conversation will also have this information. We can even ask Claude itself to write the instructions we want into the CLAUDE.md file.
=> The CLAUDE.md file can either be a personal one on the ~/.CLAUDE.md or in the project root directory.
Use the /btw to ask claude about things to not interrupt it
Use the /rewind to go back to the history if something went wrong. (Double press Esc on a empty prompt will also do the job)
Another pro tip is the /rewind and then asking Claude to summarize and compact the context window up to that point to not have unwanted things in the compaction.
We can also use the /diff command to see the changes made by the agent


Subagents help a lot with the context Window, because they allow you to search for something (for example in a unknown codebase looking for where is the payment system, and then the subagents passes in only the summary of what he did and the resutlt itself, it helps to not fill in the context window of our main chat)


Skills also can be in the ~/.claude/skills/skill-name/SKILL.md or in the project root directory under the same .claude folder. (Personal ones are useful for example for commit messages; while project ones are useful for the project itself)

  
=> Difference between skills and CLAUDE.md:
The difference is that the CLAUDE.md file is on every prompt; while the skill is loaded on demand.
We don’t have to put in the slash commands to call skills, claude knows when to apply each one.


Use /mcp to see connected MCP servers. They will be eating from the context window, so enable them only when necessary