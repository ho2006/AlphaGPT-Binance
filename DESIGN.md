---
name: AlphaGPT Binance Research Terminal
description: A dense black-and-orange local research workbench.
colors:
  primary: "#ff9d28"
  accent-light: "#ffb75f"
  background: "#090b0e"
  sidebar: "#11151a"
  form: "#101419"
  control-surface: "#151A20"
  text: "#e6e9ed"
  muted: "#aeb8c4"
  strip-text: "#c4ced9"
  border: "#34383e"
  on-primary: "#0a0d10"
  series-positive: "#47D7AC"
  series-blue: "#69A9FF"
  series-purple: "#DDA6ED"
  loss: "#E89A95"
typography:
  body:
    fontFamily: "sans-serif"
    fontSize: "14px"
  section:
    fontSize: "1.14rem"
  subsection:
    fontSize: "1rem"
  metric:
    fontFamily: "Consolas, SFMono-Regular, monospace"
    fontSize: "1.55rem"
  strip:
    fontFamily: "Consolas, monospace"
    fontSize: "12px"
  log:
    fontSize: "12px"
rounded:
  control: "2px"
spacing:
  block-gap: ".7rem"
  form-padding: "1rem"
  strip-row-gap: "8px"
  strip-column-gap: "24px"
  tab-gap: "1.4rem"
components:
  button-primary:
    backgroundColor: "{colors.primary}"
    textColor: "{colors.on-primary}"
    rounded: "{rounded.control}"
  form:
    backgroundColor: "{colors.form}"
    rounded: "{rounded.control}"
    padding: "{spacing.form-padding}"
  metric:
    typography: "{typography.metric}"
  terminal-strip:
    typography: "{typography.strip}"
    textColor: "{colors.strip-text}"
    padding: "11px 0"
---

# Design System: AlphaGPT Binance Research Terminal

## Overview

**Creative North Star: Bloomberg-style research terminal.**

The confirmed visual direction is black, orange, compact and operational. This is an Operate surface: controls, task state, data coverage and experiment evidence take priority over presentation. Chinese labels describe actions; numeric results and logs use compact, aligned text.

This record extracts the implementation in `dashboard/terminal.py`, `dashboard/workbench.py`, `dashboard/app.py` and `.streamlit/config.toml`. The inherited Streamlit widgets remain part of the system; unspecified widget states follow the installed framework rather than an invented custom specification.

**Key Characteristics:**

- Dark surfaces separated by thin rules.
- Orange action emphasis and pale orange section cues.
- Dense forms with explicit labels, status text and report-backed metrics.

## Colors

### Primary

Terminal orange marks the primary training action, selected tabs and principal chart series. Pale orange supports links, focus outlines and subsection labels. Primary buttons use the near-black on-primary text token.

### Secondary

Green, blue and purple distinguish chart series. Monthly return bars use green for nonnegative returns and the loss token for negative returns. Task status also has written labels and framework alerts; color alone is insufficient.

### Neutral

The canvas, sidebar, forms and framework controls use distinct dark surfaces. Main text is light gray; captions and metric labels use muted text. Borders establish separation without decorative panels.

**The Evidence Rule.** A colored metric or status must retain its textual label and underlying result context.

## Typography

The framework supplies the sans-serif body face. Body copy and form labels use the body token; sections and subsections follow the compact sizes in frontmatter. Metric values use a monospace stack and tabular numerals. The market strip uses compact monospace text; logs use the log size and scroll within a bounded area.

The current heading uses the framework sans-serif at 1.6rem, weight 650 and negative tracking. It is an observed implementation detail, not a reusable display-font commitment.

## Layout

The app uses Streamlit wide layout with an initially expanded sidebar. Custom sidebar width is constrained to 220–240px; the main container caps at 1800px with padding of 4rem 1.8rem 2rem. Vertical blocks use the compact block-gap token.

The workbench places four summary metrics above training and data-update forms, whose column ratio is 1.55:1. The task monitor follows the forms. This is the current workbench composition, not a requirement for every future page. Results use wide charts and tables, with tabs for related research views.

At the implemented 760px breakpoint, main padding changes to 4rem .8rem 1.2rem, heading size to 1.35rem, metric size to 1.25rem and strip column gap to 14px. The strip wraps. Column stacking and sidebar collapse otherwise remain framework behavior. This source inspection does not establish mobile usability; the recorded review capture is only 876px wide.

## Elevation & Depth

Custom styling is flat: no custom shadow or animation vocabulary is defined. Dark tonal differences and single-pixel borders provide structure. Preserve framework popover behavior without claiming a custom elevation scale.

## Shapes

Forms, buttons, inputs, selects and log frames have near-square corners using the control radius. Borders are thin and neutral. Avoid turning the compact operational surfaces into large decorative cards.

## Components

### Buttons

The primary training submit is orange with dark bold text. Secondary actions retain framework styling. Hover changes the button border to orange. Keyboard focus uses a pale-orange two-pixel outline offset by three pixels. Disabled buttons reduce opacity to one half and show a not-allowed cursor; the actual disabled state must also be set.

### Forms and inputs

Forms use a dark fill, neutral border and form padding. Field labels remain visible. Numeric inputs use tabular numerals and orange carets. Date labels explicitly indicate UTC and exclusive end dates. These labels belong with the corresponding controls.

### Navigation

The sidebar uses radio navigation for workspaces. Result-page tabs have a neutral bottom rule, the tab-gap token and orange selected text. Preserve native keyboard and selected-state semantics.

### Metrics and charts

Metric values are monospace, with muted descriptive labels. Charts use tooltips and series labels. Report-derived figures retain their interval, cost assumptions and exploration-versus-validation context near the result.

### Task monitor

Show a written state, progress, logs and any failure message. The monitor refreshes every two seconds. Logs have a 300px maximum height with overflow scrolling. The stop action appears for the selected active task when cancellation is available. Empty queues and missing reports have explanatory framework messages rather than fabricated data.

### Market strip

The wrapping monospace market strip is separated by top and bottom rules. It identifies market, assets, CUDA training and local research; it is operational context, not a decorative marketing eyebrow.

## Do's and Don'ts

- **Do** keep the orange action hierarchy, dense forms and readable labels.
- **Do** preserve focus outlines, disabled states and written failure reasons.
- **Do** use actual experiment records and retain units and UTC context.
- **Don't** infer success from progress or color alone.
- **Don't** invent motion, shadows or component states absent from the implementation.
- **Don't** claim responsive or visual validation beyond the viewports actually inspected.
