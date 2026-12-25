# ae_plans — Research Requests & Architecture Reports

This directory houses the structured research, scientific reviews, and architectural blueprints conducted by **Antigravity** for the **ArgoEBUSAnalysis** project.

## Directory Structure

```
ae_plans/
├── README.md
├── agy_research_requests/    # Research questions, audit tickets, and prompts for Antigravity
│   └── YYYY-MM-DD_<topic>_request.md
└── agy_research_reports/     # Deep-dive research reports, literature reviews, and blueprints
    └── YYYY-MM-DD_<verbose_topic_description>_review.md
```

## Workflow & Conventions

1. **Research Requests (`agy_research_requests/`):**
   * Lodged by the user or handed off from Claude when scientific review, theoretical grounding, literature lookup, or architectural decision-making is required.
   * Named with ISO dates and topic: `YYYY-MM-DD_<topic>_request.md`.
   * Must include: Context, background/observations, what failed/succeeded, and specific research questions.

2. **Research Reports (`agy_research_reports/`):**
   * Authored by Antigravity in response to requests or proactive audits.
   * Named verbosely and dated: `YYYY-MM-DD_<verbose_descriptive_slug>_review.md`.
   * Must include:
     * Executive Summary & Architectural Decisions
     * Mathematical proofs, physical theory, and fluid dynamics equations
     * Exact literature citations with clickable Markdown links and DOIs
     * Concrete Python/NumPy/SciPy implementation routines and signatures
     * Cross-layer implications (Skin $0\text{--}100\text{m}$, Source $150\text{--}400\text{m}$, Background $500\text{--}1000\text{m}$)

3. **Standing Operating Directive:**
   * Antigravity routinely inspects `agy_research_requests/` at the beginning of sessions or when prompted with research tasks.
   * All reports are permanently archived in `agy_research_reports/` for instant access and long-term reproducibility.
