# Spaced Repetition — Why the Quiz Works

Latent Space includes a quiz view that tests knowledge of corpus concepts. The design is based on spaced repetition — a learning technique where you revisit material at increasing intervals.

---

## The science

Forgetting follows a predictable curve. After learning something, recall drops rapidly at first, then levels off. Each review resets the curve and makes it decay more slowly. The optimal strategy is to review just before you'd forget — not too soon (wasted effort), not too late (relearning from scratch).

Spaced repetition exploits this by scheduling reviews at expanding intervals: 1 day, 3 days, 7 days, 14 days, and so on. Items you get wrong go back to short intervals. Items you consistently get right stretch to weeks or months.

---

## How latent space uses it

The quiz view presents multiple-choice questions per concept. Progress is stored in `localStorage`:

- **Which concepts you've been quizzed on** — tracks coverage
- **Your last answer (correct/incorrect)** — feeds the status model
- **When you last reviewed** — enables time-based resurfacing

The concept status field (`gap` → `learning` → `solid`) maps naturally to quiz performance. A concept starts as `gap`, moves to `learning` after the first quiz attempt, and reaches `solid` after consistent correct answers over multiple sessions.

---

## Active recall vs passive reading

The quiz forces active recall — you have to produce the answer, not just recognise it. Research consistently shows active recall produces stronger, longer-lasting memory than re-reading or highlighting.

The corpus entries are for understanding. The quiz is for retention. Both are needed: you can't retain what you never understood, and you lose what you don't practice recalling.

---

## Design trade-offs

- **Multiple-choice** is easier to generate than free-recall but weaker for learning. It tests recognition, not production. Good enough for a personal tool; a future upgrade could add open-ended questions.
- **LocalStorage** is simple but doesn't sync across devices. Acceptable for a single-user tool.
- **Manual status transitions** (not yet automated) mean the gap/learning/solid progression requires discipline. Automating it from quiz scores is a Phase 5 goal.
