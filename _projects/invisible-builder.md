---
name: The Invisible Builder — Power BI Dataviz World Champs (Barcelona)
tools: [Power BI, DAX, Data Storytelling, Accessibility, Data Visualization]
image: /assets/img/invisible-builder.png
description: A Power BI Dataviz World Championships (Barcelona, Round 2) report on how LEGO® quietly redesigned itself for the 1-in-12 people with colour-vision deficiency — built to be felt, not just read.
featured: true
weight: 1
external_url: https://www.linkedin.com/in/sujin-arin-park
---

# The Invisible Builder

*Power BI Dataviz World Championships — Barcelona, Round 2*

> "Which one is the green one?"
>
> We were building a LEGO® set together when my partner held up two bricks and asked me that. I laughed — to me the answer was obvious. He didn't laugh. One brick was green, one was brown, and to his eyes they were the same brick.

That evening I understood we had been building in two different worlds all along. Mine had a rainbow in it. His didn't. So when this challenge handed out the **Rebrickable** LEGO dataset, I knew exactly whose eyes I wanted to look through.

**One in twelve men can't fully distinguish LEGO colours.** I asked a simple question: what does the LEGO universe actually look like for them — and has anyone at LEGO ever noticed?

## See it both ways

Every page of the report flips between **"how most see"** and **"how 1 in 12 see"** — a real colour-vision-deficiency simulation (Machado et al., 2009). Here is the report's rainbow, in both worlds:

**How most see it**
![The LEGO rainbow in normal vision](/assets/img/invisible-builder.png)

**How 1 in 12 see it (deutan simulation)**
![The same LEGO rainbow simulated for deutan colour-vision deficiency](/assets/img/invisible-builder-cvd.png)

Same bricks. Same set. A different world.

## What the data revealed

It turns out someone *did* notice. Quietly, without a single press release, LEGO has spent twenty years redesigning itself:

- **The palette exploded past 200 colours**, then shed **63% of its most confusable pairs** after the 2004 peak — more colours don't always mean more clarity.
- **The minifigure face** went from one universal yellow to **3,558 printed heads**.
- **The spare parts** in every box aren't random: LEGO deliberately duplicates exactly the pieces you're most likely to lose. **1 in every 45 parts** ships as a planned spare, and **31% of all sets** include them — a small kindness at industrial scale.

## The report, page by page

1. **The Builder You Never See** — the cover. The story starts with the builder the palette forgets.
2. **The Crowded Rainbow** — LEGO's palette past 200 colours, with the worst look-alike pairs shown as real bricks in both visions.
3. **Kind Worlds, Cruel Worlds** — a find-the-red-bricks game: 4 seconds in normal vision, 22 seconds and nothing found in deutan simulation. Every LEGO "world" ranked by how harsh its palette is.
4. **The Face Is a Color Too** — the year the single yellow face gave way to skin tones, and a wall of faces that exist in exactly one set.
5. **One Last Kindness** — how deep the spare-part kindness goes.

## Designed to practise what it preaches

Because a story about inclusive design should *be* inclusive:

- **No red-vs-green dependence** anywhere — a blue/yellow focus instead
- **High contrast** maintained across every page
- **Alt text** on every meaningful visual
- **Tab order follows the story**, with decorative elements removed from navigation
- An interactive **normal ⇄ CVD toggle** and a find-the-brick game that turns a statistic into empathy

The last page carries a dedication: *"For the builder who taught me to see color differently."*

## Details

- **Tool:** Power BI Desktop (data model, DAX, custom navigation, bookmarks, accessibility)
- **Data:** [Rebrickable LEGO database](https://rebrickable.com) · CVD simulation after Machado et al. (2009)
- **Context:** Power BI Dataviz World Championships — Barcelona, Round 2

<a class="btn btn-primary" href="/reports/The_Invisible_Builder_WorldChampsBCN.pbix" download>⬇️ Download the report (.pbix · 29 MB)</a>

> LEGO® is a trademark of the LEGO Group, which does not sponsor, authorize or endorse this project.
