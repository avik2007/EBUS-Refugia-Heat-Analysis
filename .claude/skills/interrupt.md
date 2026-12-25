---
name: interrupt
description: Stop current execution immediately and write a checkpoint file so work can be resumed later
type: rigid
---

# /interrupt — Stop and Checkpoint

When this skill is invoked, do the following **immediately and in this exact order**. Do not continue any in-progress task.

## Step 1: Stop

Cease all execution. Do not take any further tool actions related to the interrupted task.

## Step 2: Write checkpoint

Write a checkpoint file to `argo_claude_actions/checkpoint.md` (overwriting any previous checkpoint).

The checkpoint must include:

```
# Interrupt Checkpoint
Date: <today's date>

## What was completed (before interrupt)
<bulleted list of steps fully done this session, with file:line references where relevant>

## What was in progress at interrupt
<the exact step being executed, including which file/function/command was being worked on>

## What remains
<ordered list of remaining steps from the plan, copied verbatim if a plan exists>

## Relevant state
<any modified files not yet saved, partially applied changes, environment state, run_id context, etc.>

## How to resume
<one or two sentences: what the user should say to pick up exactly where this left off>
```

## Step 3: Report to user

Tell the user:
- That execution has stopped
- That the checkpoint has been written to `argo_claude_actions/checkpoint.md`
- A brief (3–5 line) summary of where things stood
- That they can type `/resume` or describe what they want next to continue
