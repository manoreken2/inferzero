# Task tests, and a super fast mode (design)

Status: 2026-12-14; step A-1's programs are built (A6), no result yet. The user: a "super fast mode
where KL is out of the window", judged by practical tests instead, and "the code must be a chained code from one file
called in another file, or a rather large codebase". Part A is the tests, part B the mode. A comes first: without it nobody can say whether B is good enough.

## Why KL is not enough here

KL compares one next token at a time with the f32 reference. It does not say whether a task still works at the end: a
wrong argument name is one token, and the program does not build. It also cannot judge a mode that picks another, equally
good word on purpose (part B, step 1). So the super fast mode gets no KL limit; it gets the limits of section A5. The
precise and fast modes keep their KL limits (0.015 and about 0.05), and the task tests come on top of them.

## Part A: the task tests

### A1. Three levels

| Level | The task | Prompt | What it catches |
|---|---|---|---|
| 1. Chain | A small C++ project of 4-8 files where a call goes through several of them. Add or change something that touches every link | 2K-8K tokens | wrong names, argument order, types, a file forgotten |
| 2. Large codebase | Real code with one bug put in. The report says what goes wrong, not where | 30K and 100K tokens | details lost over a long prompt, the wrong file blamed |
| 3. Agent session | Level 1 and 2 projects, not in the prompt: the model searches, reads, edits, builds, reads the errors | grows to 30K-100K over 10-40 steps | broken edits, repeated steps, small errors adding up |

**Level 1 is generated**, so the model cannot know it by heart and there are as many tasks as needed. A task is made from
a family, a seed and a chain length (3 to 6 files):
- names, types, constants and the order of the arguments come from the seed; look-alike names are put in on purpose
  (`load_row` / `load_rows`, `kMaxRows` 4096 / 4069);
- families to start with: a new parameter passed down the chain; a changed return type; a constant used in three files;
  a new enum value handled everywhere; a function moved to another file; two units mixed up (bytes / KiB); an error that
  must reach the first caller; a computed table whose values must be exact (the sums);
- the generator also writes the right solution and the hidden tests. Each task is checked when it is made: the start
  must fail the hidden tests and the right solution must pass them.

**Level 2 is our own code.** Parts of this repository build without a GPU and already have tests: `src/json.h`,
`tools/sampler.h`, `tools/tool_constraint.h`, `tools/api_compat.h`, `src/http.h`, `zero/tier_free.h`,
`zero/xram_plan.h`, `src/prompt_plan.h`, `zero/xcache.h`, `tools/doc_reader.h` and others. One bug is put in by hand,
about 50 of them to start; the module's own test is the hidden test, and it must fail with the bug. The rest of the prompt
is filled with other real files of the repository (there is enough for 100K tokens) and the failing file's place in it
changes: near the start, in the middle, near the end. Where the test does not show a bug, the bug is not used.

**Level 3** gives the model five tools: list files, search, read a part of a file, replace text in a file, and build and
run the visible tests. It ends when the model says it is done, after 40 steps, or at the token limit.

### A2. How the model answers

- Levels 1 and 2: one reply, with tool calls `replace_text(path, old_text, new_text)` and `new_file(path, text)`.
  `old_text` must be in the file exactly once, as in the agents people use. This tests exact copying, where one wrong
  character is a failed edit.
- The server keeps the form of a tool call right by itself (`tools/tool_constraint.h`), in every mode. So a tool call
  that cannot be parsed should never happen; what can go wrong is its content. The constraint stays on, as for users.
- Greedy (temperature 0) and thinking off in levels 1 and 2: short, repeatable, and no second thoughts that hide a slip.
  Level 3 runs as a client would: thinking on, the model's own sampling settings, a fixed seed per task.
- Nothing of an earlier prompt is reused, so every prompt is really computed in the mode under test:
  `--no-prefix-cache` turns off the copies on disk, and every request says `"cache_prompt": false`, because a slot
  would still keep the start it shares with the last request (the same system text and tools in every task).
  `task_run` checks `timings.cache_n` = 0 in every answer.
- All edits go in one reply, and the prompt says so. A model may still stop after its first call to wait for its
  result. That has a result of its own, "stopped early" (A3), and is counted before anything is tuned. If it is common,
  the tool answers a neutral "received" (never whether the edit applied) and the model gets another turn, at most 8; the
  report then says how many turns each solved task took, so that modes stay comparable.

### A3. What is counted

For each task: **passed** (it builds and the hidden tests pass), and the first thing that went wrong. The hidden test
prints a word chosen at scoring time after its last check, and only that word counts: a program that ends early with
exit code 0 has not passed.
1. an edit that does not apply (`old_text` not found, or found twice), or a file that does not exist;
2. it does not build: a name that does not exist, wrong arguments or types, other;
3. it builds and a hidden test fails (a wrong number is listed apart);
4. a loop: the same piece of 100 or more characters five times in a row (the API gives text, not tokens), the same tool
   call with the same arguments three times in a row. The token limit reached is counted on its own line;
5. stopped early: the reply ended with files of the task left untouched. It is listed apart from "does not build".

The report also has the tokens, the time and the tokens a second. A mode that writes twice as much is not faster.

### A4. Fair comparison

- **The same tasks in every mode**, compared task by task: how many only mode X solves, how many only mode Y solves.
- **A control run.** Any change of the logits, a harmless one too, flips some greedy answers. So the precise mode is run
  a second time with a change known to be harmless (another prompt chunk size, its KL checked), and that shows how many
  tasks flip for no reason. A mode's loss counts only beside this.
- **The right difficulty.** If precise mode solves 95 % or 20 % of the tasks, they show little. The chain length and the
  prompt length are chosen so that it solves 50-80 %.
- **Once, llama.cpp** on the same GGUF and the same tasks: if our precise mode is clearly worse than it, that is a bug
  of ours to find first.

### A5. How many tasks, and the limits

With 10 % of the tasks flipping between two modes, a comparison of N tasks is uncertain by about 1.65 x sqrt(0.10 / N):

| Tasks | Uncertain by (95 %, one side) | Can show (4 times out of 5, if there is no real loss) |
|---|---|---|
| 60 | 6.7 points | a loss under 10 points: a first look only |
| 250 | 3.3 | under 5 points |
| 700 | 2.0 | under 3 points |

Set now, before any result, against precise mode, for levels 1 and 2 together:

| | Shipped as opt-in | Recommended by the launcher |
|---|---|---|
| Solved tasks | a loss of 5 points or more ruled out (250 tasks) | 3 points or more ruled out (700 tasks) |
| Edits that fail, loops | not clearly more than the control run | the same |
| Level 3 | 40 sessions, no sign of a collapse | 100 sessions, the same rule as solved tasks |
| Speed | at least 15 % less time for the whole task set | the same, on two kinds of card |

"Flip" is 10 % here as a guess; the control run gives the real number, and the task counts follow from it.

**Measured (2026-12-15, a Pro B60, the first 60 tasks, Qwen4 Q2_K_XL): 23 %.** Precise mode against itself with
`ARC_HC_W8=0` (the mixers in f32): 51 of 60 answers differ, 7 tasks lost and 7 won, 32 pass in both. (`--chunk 1024`,
the first control, gave the same 60 answers word for word: no control.) The limits stay; the task counts grow to
**570** (under 5 points) and **1,600** (under 3 points). Today's fast mode on these 60: 35 pass, 7 lost and 10 won, a
first look only: a loss of up to ~6 points still fits.

### A6. The tools

No Python (AGENTS.md). Three small programs, each with one job:
- `bench/task_gen.cpp`: makes the tasks from a list of seeds; the level 2 bugs are patch files in `bench/tasks/`;
  `task_gen --apply` puts an answer's edits into a fresh copy of the task: bash cannot read the JSON, and applying an
  edit exactly is half of the test. It refuses a path outside the task's folder;
- `bench/task_run.cpp`: sends the tasks to a running server over the normal API and writes what the model answered, one
  file a task. It continues after a stop. It does not build or run anything the model wrote;
- `bench/task_score.sh`: builds and tests the answers, in WSL or Linux, and writes the report.

Every raw answer and the list of seeds are kept, so a later fix of the scoring runs over the same answers without a GPU.

**The model's code is never run on a contributor's machine** in levels 1 and 2: they run the first two programs and post
one results file, and the scoring happens here. No compiler is needed on their side. The scoring itself runs without
network, as a user without rights, in a temporary folder, with limits on time, memory and disk. Level 3 has to build as it
goes, so it runs only inside that closed box, in WSL or Linux.

**The box has a root of its own.** WSL runs as root, the Windows drives are writable from it and Windows programs start
from it, so a user without rights in a temporary folder is not enough. The box is an empty root with `/usr`, `/lib` and
`/bin` read-only and one work folder: no `/mnt`, no home, no WSL socket; its own network (none), processes and users;
limits on time, memory, processes and file size. Compiling happens inside it too. It needs `unshare`, `setpriv` and
`prlimit`, which Ubuntu has. Before any answer is built, the script tests the box: code inside tries to reach a Windows
drive, a file of the user's home, the network and a Windows program, to start processes without end, to write a huge
file, and to leave a process running. Each must fail, or the script stops; it never goes on without the box.

How a contributor runs them: [task-tests.md](task-tests.md), which the packages hold too.

On the laptop the server runs under `gpu_guard` with `-WaitS 60`: the guard otherwise gives the program its own long
limit, and a hang would be noticed only after hours.

Expected time for levels 1 and 2 on a card: the tokens divided by its speeds. For example 250 level 1 tasks of 5K prompt
and 1K answer tokens at 2,000 and 60 tok/s take about 80 minutes; 60 level 2 tasks of 40K take about 37. `task_run`
prints its own estimate after the first five tasks. The laptop is used for correctness and small sets.

## Part B: the super fast mode

Opt-in, one name for everything below, shown in the launcher as "answers may differ from the model's own". It starts from
fast mode. Qwen4-35B-A3B first. Each step is measured alone, speed and tasks, and dropped if it doesn't pay.

1. **Looser drafting.** Today a drafted token is kept only when it is the token the model itself picks. Looser: it is
   also kept when the model gives it at least a share `t` of its best token's probability. The full model still looks at
   every token; only near-ties are decided in the draft's favour.
   - First a count, no change of the output: how many rejected drafts would pass at t = 0.7, 0.5 and 0.3, on the story,
     code and chat prompts. It gives the most the idea can bring, before anything is built. If the accepted drafts a step
     grow by less than 15 % on stories at t = 0.3, the step ends there.
   - Strict inside tool calls and wherever a schema or a grammar applies. Level 1 decides whether code blocks must be
     strict too.
   - It costs no extra GPU work where the verified rows are read whole; where the GPU sends only a short list of
     candidates, the draft's own value has to be in that list.
2. **Rougher prompt maths.** The mixers in one pass with a scale per 32 values: +15.6 % on an A770's 4K prompt, KL on
   code 0.019 -> 0.031 (#125). Then each other product that takes two passes today, one at a time, by what it saves.
3. **The splits' sums in int8** (closed for the KL on Qwen4: 0.038): only here, only with 2 or more cards.
4. **Rejected for this mode too** (the user's rules): choosing or skipping experts by what is cached, and fewer keys in
   Qwen4's attention. Smaller weights are not part of it either: that is another GGUF, which anyone can choose today.

## Order

| Step | What | Needs | Ends with |
|---|---|---|---|
| A-1 | `task_gen` with 3 families, `task_run`, `task_score`; 60 tasks; the chain length tuned once, then new seeds | contributors' cards; the scoring here | precise mode's score (about 12 points either way), each family apart, how often it stops early |
| A-2 | All families, the level 2 bugs, the control run, llama.cpp once | the laptop, one fast card | the real flip rate, the final task counts |
| A-3 | Today's fast mode against precise; the one-pass mixers (#125) | an owner's card | a first useful answer, without any new mode |
| B-1 | The count of near-tie drafts | the laptop | build it or stop |
| B-2 | Looser drafting, opt-in | B-1, A-2 | speed and solved tasks |
| A-4 | Level 3 | A-2 | agent sessions for B-2's winner |
| B-3 | Rougher prompt maths, one change at a time | A-2 | the mode's final list |

A-1 to A-3 are useful without the mode: they also test the fast mode we ship, other quantizations, and bugs that KL does
not show.
