# Unslop review

Checklist: Unslop by Damir Sokolovsky, CC BY 4.0, commit 620163e (SKILL.md and references/signs.md). Screenshots looked at as images: qa/screenshots/desktop-home.png (first QA run), qa/screenshots/tablet-text-200.png and qa/screenshots/phone-text-250.png (second run). 3 of the 3 allowed.

## Signs found and fixed

- Visuals: in the first run the similarity matrices read as a faint grid. The shade ramp was linear up to 0.8, so most cells were near the panel colour, and the cluster lines were drawn at full muted strength and outweighed the data. Fixed: square-root ramp up to 0.8 and cluster lines at 45% opacity, so the cluster blocks and the red near-copy cells lead.
- Type at 250%: the h1 and the evidence values squeezed into narrow columns on a phone (QA run 1). Fixed: smaller h1 and h2 below 60rem, side padding in viewport units, evidence and compare sheets stacked label over value.
- Spacing: the skip link widened the page at 250% text. Fixed with a max width.

## Signs checked and absent

- Surfaces and colour: one page tone and one panel tone, no gradients, glows, blobs or glass. The red accent means "pair above 0.8" in both matrices, plus links, the lead figure and the selected dot in the chart.
- Type: headings at 400 and 500, sentence-case labels, no uppercase tracking, figures in one mono face with tabular numbers.
- Icons and emoji: none.
- Copy: no greeting, no exclamation marks, no hype words, no trailing periods on buttons. Every number on the page carries its setting.
- Components: one chart with one series colour and one highlight; no badges or pills; buttons use a 4px radius.
- Hero: an asymmetric split with the research object (one saved matrix) as the only visual, and one action.
- Motion: only the user-started deletion walk (3 steps, stops at the end, pauses on hidden tabs, hidden under reduced motion).

## Not verified

- The phone 250% screenshot is 30756 px tall and was only seen scaled down, so its legibility rests on the QA checks (no overflow, no squeezed text) more than on the image.
- No spoken screen-reader session and no test with people.
