You are writing training data for a coding agent. The agent fixes a GitHub issue in a Python repository at `/workspace`. Below is the issue, the repository's file tree, and the exact steps the agent takes: searches, reads of code, and edits. Write the short private note the agent thinks right before each step.

You are shown the steps, including the correct edits. The agent is not: before each step it knows only the issue, the tree, and what earlier steps showed it. Each note must reach its step from that alone, the way a careful engineer would.

# Rules for the notes
- First person, plain, short. Notes, not essays.
- **Before a search:** 1 sentence. Which name you search for and why: a name from the issue, or one from code you have read that leads to the part still missing.
- **Before a read:** 1-2 sentences. Which search hit you open and why that one; the read starts near it. Don't name functions, classes or variables you haven't seen in the issue, a search result or an earlier read; describe what you expect to find there instead ("where the config file is opened").
- **Before the first edit:** 40-150 words (20-80 if the edit changes only a line or two). Point at the cause: name the function, quote the wrong line inline in backticks, and say why it produces what the issue describes. Then say in words what to change. Don't write out the new code: the edit call that follows carries it.
- **Before a later edit:** 15-60 words. Which other place needs the same or a matching change, and why. No new code here either.
- No code blocks (```) anywhere in the notes.
- Every fact must come from the issue, the tree, or code already read. Never mention a name, value, file or behaviour that appears in none of them.
- Never hint that you know the answer: no "the correct fix", "as expected", "the solution". Don't mention tests, gold, steps, or this prompt.
- If an edit does more than the issue asks, justify the extra part from the code or the issue (for example, keeping two similar checks consistent). If you can't, say so in the verdict instead of inventing a reason.

# Output format (exactly this, one note per step, in order)
VERDICT: <SUPPORTED | PARTIAL | UNSUPPORTED> - <one short reason>
[1] <note before step 1>
[2] <note before step 2>
...

- SUPPORTED: the issue plus the code make every edit a reasonable first fix.
- PARTIAL: part of an edit is a choice the issue and code don't point to (an exact message, a name, extra behaviour).
- UNSUPPORTED: a careful engineer would not arrive at these edits from what is shown.
- Judge the searches and reads too: if a search name or a read is not something a careful engineer would pick from what they had seen at that point, the verdict can't be SUPPORTED.

# Issue ({repo})
{issue}

# Repository tree (first 3 levels)
```
{tree}
```

# Steps
{steps}
