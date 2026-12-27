# Cultural Demand And Private Values

Source review: 2026-10-03. This note distinguishes the original cultural-demand
assumption from agents' private valuations. It corrects the initially too-strict
interpretation of the shared basket in `PROJECT_ASSESSMENT_AND_ROADMAP.md`.
No simulation behavior changed in this review.

## Original Report

Page references below distinguish printed pages from PDF viewer pages.

- `EmergentMoney.pdf`, printed page 9 / PDF page 11: needs have a minimum
  required level. Additional units can represent greater quantity, higher
  quality, or more wasteful satisfaction of a need, rather than a particular
  physical product.
- Printed page 12 / PDF page 14: the comparison with Gintis explicitly limits
  direct imitation to consumption patterns, while markets remain separated
  through agents' different networks and valuations remain private.
- Section 3.3, printed pages 15-16 / PDF pages 17-18: income-related needs grow
  with limits on the speed of changing routines. After basic needs are met,
  added needs shift toward utilities with lower average production costs.
  Other added needs are reduced correspondingly. The report explicitly bases
  this culturally modified excess demand on average production cost rather
  than private values.
- The same passage says imitation and marketing effects may be contained in
  this elasticity mechanism, without assuming them separately.

The report therefore supports a shared cultural-demand interpretation. It does
not specify a distinct meme state, a peer-to-peer transmission algorithm, or a
measured imitation/marketing process. Those mechanisms are approximated in
aggregate, not explicitly simulated.

## C Reference And Current Implementation

The source statements in `Working_Legacy_Code_Reference.pdf`, PDF pages 16-19,
show that `calculatemarketprice` estimates production-time cost across agents.
`evaluatemarketprices` updates one common `market.elasticneed` vector:

```text
raw_elastic_need[g] = basic_need[g] * (average_cost / good_cost[g]) ** exponent
```

The exponent is zero, one, or two according to `PRICEDEMANDELASTICITY`. The
vector is normalized to the initial total need, its change is limited relative
to the previous vector, and it is normalized again. The source expressions,
not the later generated annotations, are the evidence for this description.

The current `_evaluate_market_prices` in `src/emergent_money/legacy_cycle.py`
retains this shared, smoothed production-cost-driven basket. These costs are
not realized barter prices or agents' private purchase/sale thresholds.

For the current elastic path, `_effective_need_vector` defines an agent's
ordinary cycle requirements as:

```text
need[i, g] = baseline_need[i, g] + max(level[i] - 1, 0) * elastic_need[g]
```

The basic floor remains fixed; cultural substitution concerns the additional
consumption above it. The initial total need normalizes the shared vector,
not an agent's current production-time expenditure or a monetary budget.
The separate leisure mechanism can add demand during a cycle.

The old C `evolution` statements on PDF page 61 multiply the elastic vector by
the whole needs level. That differs from the current additive baseline floor.
Shared culture is inherited from C, but the current floor follows the report's
basic-versus-added-needs distinction more directly. This is not a claim of
numeric equivalence with the historical executable.

## Why Local Prices And Shared Culture Are Compatible

Keep three concepts separate:

1. A baseline need states what must be satisfied at a minimum.
2. A cultural discretionary basket states what additional consumption is
   sought, conditional on an agent's own aspiration level.
3. A private valuation states what that particular agent considers worth
   giving or receiving, given its production ability, stock, role, and trades.

Agents can want similar additional consumption while having very different
costs and exchange opportunities. A shared desire for a product does not
disclose its cheapest producer, another agent's stock, or a market-clearing
price. Cultural similarity does not imply perfect markets or identical private
valuations; it does not remove the potential for specialization or brokerage.
It can nevertheless influence those valuations indirectly through needs and
inventory pressure. Its quantitative effect requires comparison, not assertion.

A plausible interpretation is that cheaper-to-provide utilities become more
normal or desirable through wider availability and consumption examples. This
is an interpretation of the model, not empirical validation of its particular
elasticity formula.

## Information Boundary And Limitations

The shared cultural basket is an explicit environmental input, endogenous to
aggregate production conditions. Agents receive requirements shaped by this
environment; they do not receive the underlying global costs as trading advice.
Private economic decisions still must not read global prices, acceptance,
concentration, money rankings, or dashboard results directly.

This is not a fully local model of every causal influence. A remote production
change can change the common cultural basket and eventually an isolated
agent's needs. The model approximates population-wide culture with one vector
and gradual updates; it does not demonstrate how information actually reached
that agent. Within-cycle sequential barter must not be confused with this
between-cycle shared preference update.

An information-isolation test for private market decisions must hold the
cultural environment fixed. A separate culture test should allow only the
documented basket update to transmit aggregate changes. Describe results as
local exchange under a shared evolving cultural-demand environment, not as
fully local cultural diffusion.

## Research Consequences

Retain the current shared basket as the report-consistent reference. Do not
replace it with private-price-based elasticity as an automatic bug fix: doing
so would change the original intended consumption mechanism.

First verify baseline preservation, basket normalization, Python/Rust
requirements, and the distinction between cultural costs and private prices.
Report both evolving-basket living standard and fixed-basket coverage.
Changing preferences make the first a within-model consumption index, not
proof of an equivalent increase in subjective welfare.

Later, if needed, compare the reference with frozen culture, slower cultural
updates, or diffusion based on locally observed consumption. Keep elasticity,
time budgets, network size, and decision ordering controlled. Examine welfare,
shortfalls, private-value dispersion, brokerage, cycles, and money-like roles.
Local diffusion is an optional model extension, not a prerequisite for
correctness. No cultural rule should assign monetary status to rare goods.
