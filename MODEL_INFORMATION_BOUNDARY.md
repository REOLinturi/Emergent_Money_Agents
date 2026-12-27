# Model Information Boundary

Source clarification, 2026-10-03: the original report deliberately combines private local valuations with culturally modified additional demand based on average production costs (section 3.3, printed page 16 / PDF page 18). `CULTURAL_DEMAND_AND_PRIVATE_VALUES.md` documents this environmental assumption and its limits. Direct-friend reputation still needs an explicit observation protocol; this clarification is not a claim that all current decision inputs have passed an audit.

## Rule

Agent-specific economic evidence must come from the agent's own state and local observations. The shared cultural-demand environment below is an explicit model assumption, not permission to use global market knowledge when trading.

Allowed decision inputs:

- the agent's own stock, needs, role, prices, efficiency, and recent production/trade history
- direct acquaintance slots currently known to that agent
- attempted or executed trades with those direct acquaintances
- dyadic transparency learned for that direct acquaintance and good
- per-friend acceptance evidence such as `friend_purchased` and `friend_sold`
- the documented baseline and shared cultural discretionary basket as requirements, not the aggregate production-cost data used to update that basket

Forbidden decision inputs:

- global market averages or totals used directly as private valuation, opportunity, or acceptance evidence
- whole-population role counts, concentration, or money-score rankings
- checkpoint-level dashboard metrics
- another agent's hidden history unless it is visible through a direct trade relationship
- ex post analytics such as Gini, rare-money share, or value-weighted monetary scores

## Implementation Implication

Dashboard and analytics metrics may aggregate globally, but those metrics are observational only. They must not feed back into cycle decisions, candidate selection, role choice, price adjustment, stock limits, or acquaintance renewal.

The cultural-demand update is a separate, explicitly allowed environmental
feedback inherited from the report: `_evaluate_market_prices` uses aggregate
production-cost estimates to update a common discretionary basket. Agents'
requirements use that basket above their unchanged basic floor. Agents are not
given the global cost vector as a purchase/sale price, cheapest-seller signal,
or monetary ranking. This does not simulate local cultural diffusion: remote
production can affect local needs through the common environment. Results must
describe that assumption rather than claim fully local causation for culture.

The opt-in local-liquidity heuristic follows this boundary. It can increase a surplus inventory target only when the active agent has observed direct friends accepting the good, and combines that with the agent's own recent turnover. It does not read global acceptance, global monetary scores, or population-level prices.

The transaction-value accounting added for monetary diagnostics is also observational. It records the value implied at the time of executed trades so that reporting does not have to infer value later from current private prices. It does not alter trade acceptance or price updates.

The monetary-role score is an ex post merchant-intermediation diagnostic. It counts recent purchase, sale, inventory-inflow, and observed value flows only for agent-good cells currently in the retailer role. This separates goods acquired for resale or later exchange from ordinary consumption stock inflow.

The opt-in exchange-media reserve heuristic follows the same boundary. It can
raise a surplus inventory target only from direct friend acceptance evidence,
dyadic transparency, the agent's own recent turnover, the agent's own exchange
budget, and the agent's own buy/sell thresholds. It does not use global rarity,
global money rankings, or dashboard-level exchange-media scores.

## Validation Rule

The [personal-price experiments](PERSONAL_PRICE_TRIALS.md) use a private
interval from the previous end of the agent's turn to the next. The agent
only knows its own amounts and reservation values and the terms of its
completed dyadic exchanges. The delivery variant assumes both parties
observe the quantity dispatched and the quantity that arrives in that
exchange. Neither party observes the other's subsequent consumption or
profit. No downstream price, network totals, rarity labels or retrospective
liquidity measurements enter the rule. The four-period window contains
actual sales observations, not a population-wide update barrier.

Every new heuristic that changes decisions must state its information source explicitly and have a regression test proving that it does not activate from global-only evidence. Every new dashboard metric must be documented as observational and kept outside the simulation decision path.

Test private-decision isolation while holding the cultural basket fixed.
Separately test the allowed cultural update, baseline floor, and normalization.
A locally diffusing culture would be a versioned extension, not a required
repair of the shared-basket reference.
