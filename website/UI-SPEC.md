# UI spec: near-copy units and the dropout rise in modularity

## Audience and job

A researcher who knows the paper, or a reader who knows neural networks but not this paper. In under a minute they should learn the question (do near-duplicate hidden units carry the rise in Q* that dropout causes?), what the paper showed, what we reproduced, what our deletion test found with its denominator and control, and the main limit. In five minutes they should open one network layer, see its near-copy pairs, compare it with a network from the other arm and export a case card that a bundled checker accepts.

## Visual direction from the research object

The object is the unit similarity matrix: one hidden layer, 64 units, every pair scored by normalized covariance (S-hat^cov), ordered so that each Q* cluster forms a block on the diagonal. The paper prints four of these at increasing dropout. Our test is about the darkest cells in those blocks, the pairs above 0.8. So the page is a proof sheet: matrices printed in a neutral grey ramp on paper, and the near-copy pairs marked in one red, the way an editor marks a proof. The red means "near-copy above 0.8" wherever it appears, and nothing else on the page uses it except links and the focus of the selected case.

## Type pairing

- Headings: Palatino (system stack: Palatino, "Palatino Linotype", "Book Antiqua", Georgia, serif), weight 400 and 500.
- Text and controls: Helvetica Neue (system stack: "Helvetica Neue", Helvetica, Arial, sans-serif), 400 and 500.
- Figures, unit ids and run names: Menlo (Menlo, Consolas, monospace) with tabular figures.
- Scale 1.25 from a 1rem base: 0.8, 1, 1.25, 1.563, 1.953, 2.441rem. Body line height 1.55, headings 1.2.

## Palette with contrast

Light: page #f6f4ee, panel #fcfbf8, text #1d1c19, muted #57534a, accent #a41808, control border #857f72. Dark: page #15130f, panel #1f1c17, text #ece7dc, muted #ada698, accent #f08a72, control border #8a8477. Matrix ramp from the panel colour (similarity 0) to #b5aea0 light or #4a463d dark (similarity 0.8), with near-copy cells in the accent; the accent stays at least 3:1 against the darkest ramp cell. All declared pairs are in palette.json and pass 4.5:1 for text and 3:1 for lines and controls.

## Spacing

4px base; steps 4, 8, 12, 16, 24, 32, 48, 64. Groups use 8 to 12 inside and 32 to 48 between sections. Content width 72rem; prose measure 38rem.

## Layout archetype

Proof-sheet split. First screen: left column holds the question, what the paper showed, our finding with its denominator, the random-deletion control and one action ("Open this layer in the bench"); right column holds one saved layer (p 0.5, run 100, layer 1) with its near-copies marked. Below: the paper half and our half side by side under headings that name their setting, then the layer bench (network list, layer switch, matrix with a three-step deletion walk, evidence sheet, compare picker, export), then one measured chart (D per network, two rows), then closed disclosures for methods, checks, limits and unrun work, sources and licenses. Columns stack below 60rem and at 200% text.

## Signature visualisation

Twin-marked similarity matrix: one hidden layer's live units in Q* cluster order, cell shade from similarity, cluster blocks separated by hairlines, every pair above 0.8 filled in red. The deletion walk has three states: full matrix, near-copies marked, near-copies removed (the units kept at tau 0.8). Drawn on canvas with a text description of the counts beside it.

## Control states

Buttons and selects: 44px minimum, 1px control-border outline, hover darkens the panel one step, pressed state via aria-pressed with a solid text-colour fill, focus ring 3px in the text colour with 2px offset, disabled at muted colour with no pointer. Network list is a native select; layer switch and walk steps are buttons with aria-pressed.

## Motion

Only the deletion walk moves, and only when the visitor presses Play: three steps at 1.2 s each, then it stops. Pause at any time; a hidden tab pauses it. Under reduced motion the Play button is hidden and the three step buttons show each state directly. No load animations, no hover scaling.

## Copy tone

Plain and specific. Each number carries its denominator and setting, and comes from claims.json or from the validated per-network data. Sentence-case labels, no trailing periods on buttons, no exclamation marks. The differing setups (20-epoch cap against the paper's up to 500 epochs) sit beside the claims they limit.

## References used

1. The paper's Figure 3 top row (four S-hat^cov matrices at increasing dropout, read at the reading stage): decided the signature, matrices in cluster order.
2. Unslop, references/signs.md (Damir Sokolovsky, CC BY 4.0, commit 620163e): one accent used for one meaning, no gradients or glows, sentence-case labels, one chart with a single highlight colour.
3. The /ui skill's type and spacing scales (1.25 ratio, 4px base): the type scale and spacing steps above.
4. The site starter's base.css (stack-grid, pair-list, scroll-region): the evidence sheet and the compare row stack at 200% and 250% text instead of squeezing.
