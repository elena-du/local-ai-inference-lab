# Update notes

The core lessons (00-13 and the capstone) teach concepts and are **edited in
place** when a product changes. Update notes are the **history**: each one
records what changed in one period and which lessons were edited because of
it. They never become the only place a fact lives.

| Note | Period | Headline |
|---|---|---|
| [2026-12: Windows ML adds a second engine](2026-12_windows-ml-cgc.md) | Oct-Dec 2026 | Ignite 2026: CGC, Runtime API, Task APIs (all experimental) |

## Quarterly update process

Every 2-3 months:

1. **Re-verify** every row in [FACTS](../FACTS.md). Edit the listed lessons in
   place where a fact changed.
2. **Write one note** here, named `YYYY-MM_topic.md`, using the template below.
3. **Replace** [CURRENT_STATE](../CURRENT_STATE.md) with today's status and
   decision guide.
4. **Re-run** the recorded steps whose output changed, and update their
   **Recorded** labels and dates.
5. **Run the course checker** (`python tools\check_course.py`). It fails on
   broken links, bare lesson references, encoding damage, or stale numbering.
6. Add the note to the table above.

A new concept that every learner needs becomes a **core lesson**, inserted
before the capstone. A product update that only some learners need stays a
**note**.

## Note template

```markdown
# Update note, YYYY-MM: <headline>

**Period:** <dates> · **Sources:** <links> · **Verified on:** <machine>

## What changed
## What it means for learners
## Lessons edited
| Lesson | Change |
## Try it (optional)
## Still unknown
```
