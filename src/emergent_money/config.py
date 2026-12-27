from __future__ import annotations

from dataclasses import dataclass

import numpy as np


STANDARDIZATION_MODES = frozenset(
    {
        "none",
        "rare",
        "common",
        "rare-gradient",
        "common-gradient",
        "random",
    }
)

STORAGE_CLASS_MODES = frozenset({"none", "mod3", "rare-good"})
BUFFER_RULES = ("cover", "buffer", "pause", "staged", "stocked")
PROPOSAL_RULES = ("modest", "split", "prudent", "steady", "self-funded", "turnover", *BUFFER_RULES)
BUDGET_RULES = ("ready", "working", "gradual", "gradual-working", *PROPOSAL_RULES)
SURPLUS_RULES = ("legacy", "clamp", "passive", "bounded", "uses", *BUDGET_RULES)
CONSUMPTION_RULES = ("proportional", "residual", "baseline")
TRANSPARENCY_LEARNING_MODES = frozenset({"legacy-volume", "recent-count"})


@dataclass(slots=True)
class SimulationConfig:
    population: int = 10_000
    goods: int = 30
    acquaintances: int = 100
    active_acquaintances: int = 24
    demand_candidates: int = 4
    supply_candidates: int = 4
    base_good_id_offset: int = 0
    base_good_id_stride: int = 1
    seed: int = 2009
    initial_efficiency: float = 1.0
    gifted_efficiency_bonus: float = 1.0
    gifted_efficiency_floor: float = 1.5
    talent_probability: float = 0.20
    initial_stock_fraction: float = 1.0
    initial_price: float = 1.0
    initial_transparency: float = 0.70
    stock_limit_multiplier: float = 2.0
    activity_discount: float = 0.80
    spoilage_rate: float = 0.10
    experimental_storage_class_mode: str = "none"
    experimental_poor_storage_spoilage_multiplier: float = 2.0
    experimental_medium_storage_spoilage_multiplier: float = 1.0
    experimental_good_storage_spoilage_multiplier: float = 0.25
    experimental_poor_storage_target_multiplier: float = 0.5
    experimental_medium_storage_target_multiplier: float = 1.0
    experimental_good_storage_target_multiplier: float = 2.0
    max_leisure_extra_multiplier: float = 1.0
    leisure_stock_trade_bias: float = 0.35
    history: int = 4
    price_demand_elasticity: int = 2
    basic_round_elastic: bool = True
    stock_spoil_threshold: float = 2.0
    price_reduction: float = 0.95
    price_hike: float = 1.05
    price_leap: float = 1.30
    legacy_price_floor: float | None = None
    use_value_price_floor_fraction: float = 1.0
    max_rise_in_elastic_need: float = 1.01
    max_drop_in_elastic_need: float = 0.98
    max_stocklimit_decrease: float = 0.95
    max_stocklimit_increase: float = 1.20
    max_efficiency_downgrade: float = 0.98
    max_efficiency_upgrade: float = 1.05
    max_needs_increase: float = 1.50
    max_needs_reduction: float = 0.70
    small_needs_increase: float = 1.05
    lifestyle_promotion_threshold: float = 1.05
    small_needs_reduction: float = 0.95
    switch_time: float = 1.0
    min_trade_quantity: float = 0.5
    trade_rounding_buffer: float = 1.0 / 3.0
    experimental_local_liquidity_stock_bias: float = 0.0
    experimental_local_liquidity_min_sales: float = 2.0
    experimental_aspirational_stock_target: float = 0.0
    experimental_exchange_media_reserve_bias: float = 0.0
    experimental_exchange_media_reserve_min_acceptance: float = 0.01
    experimental_exchange_media_reserve_bootstrap_floor: float = 1.0
    experimental_standardization_mode: str = "none"
    experimental_standardization_strength: float = 0.0
    experimental_standardization_random_seed: int = 0
    experimental_transparency_learning_mode: str = "legacy-volume"
    experimental_endogenous_standardization_strength: float = 0.0
    experimental_endogenous_standardization_need_power: float = 0.5
    experimental_session_replan_passes: int = 1
    experimental_session_replan_after_trade: bool = False
    experimental_session_disable_replan_cache: bool = False
    experimental_session_disable_offer_prefilter: bool = False
    experimental_session_pairwise_offer_exhaustion: bool = True
    experimental_session_candidate_depth: int = 1
    cuda_friend_block: int = 12
    cuda_goods_block: int = 25
    experimental_hybrid_batches: int = 0
    experimental_hybrid_frontier_size: int = 0
    experimental_hybrid_seed_stride: int = 9_973
    experimental_hybrid_consumption_stage: bool = False
    experimental_hybrid_surplus_stage: bool = False
    experimental_hybrid_block_frontier_partners: bool = True
    experimental_hybrid_preserve_proposer_order: bool = False
    experimental_hybrid_rolling_frontier: bool = False
    experimental_parallel_phenomenon_exchange: bool = False
    experimental_session_clearing_phenomenon_exchange: bool = False
    experimental_native_stage_math: bool = False
    experimental_disable_native_cycle_bridge: bool = False
    experimental_native_exchange_stage: bool = False
    experimental_agent_basket_planning: bool = False
    legacy_extra_demand_round: bool = False
    use_exact_legacy_mechanics: bool = True
    experimental_stock_f64: bool = False
    experimental_no_roundtrip: bool = False
    tce_f64: bool = False
    experimental_trade_memory: bool = False
    experimental_inventory_bid_limit: bool = False
    experimental_personal_prices: bool = False
    experimental_retail_price_window: int = 1
    experimental_retail_replacement_floor: bool = False
    experimental_retail_floor_in_scarcity: bool = False
    experimental_retail_step: bool = False
    experimental_price_gross_outflow: bool = False
    experimental_producer_deliveries: bool = False
    experimental_liquidity_single_inflow: bool = False
    experimental_complete_price_observations: bool = False
    experimental_surplus_rule: str = "legacy"
    experimental_consumption_rule: str = "proportional"
    experimental_retail_hold_bid: bool = False

    @property
    def price_memory_width(self) -> int:
        # Current flows, preceding sales (sum/count), optional landed value and volume.
        return (2 * (self.experimental_retail_price_window + int(self.experimental_retail_replacement_floor))
                + int(self.experimental_producer_deliveries)
                + int(self.experimental_surplus_rule in ("passive", "bounded")))

    @property
    def requires_stock_basket(self) -> bool:
        return (self.experimental_stock_f64 or self.experimental_no_roundtrip
                or self.experimental_trade_memory or self.experimental_inventory_bid_limit or self.tce_f64)

    def __post_init__(self) -> None:
        if self.experimental_retail_hold_bid and (not self.experimental_price_gross_outflow
                or not self.experimental_complete_price_observations
                or self.experimental_retail_replacement_floor or self.legacy_price_floor is not None):
            raise ValueError("Bid hold requires complete gross observations and the ordinary use-value floor")
        if self.experimental_consumption_rule not in CONSUMPTION_RULES:
            raise ValueError("Invalid experimental consumption rule")
        if self.experimental_consumption_rule != "proportional" and (
                not self.experimental_complete_price_observations or not self.basic_round_elastic):
            raise ValueError("Consumption trial requires complete price observations and elastic demand")
        if self.experimental_surplus_rule not in SURPLUS_RULES:
            raise ValueError("Invalid experimental surplus rule")
        if self.experimental_surplus_rule != "legacy" and not self.experimental_complete_price_observations:
            raise ValueError("Surplus experiments require complete price observations")
        if self.experimental_surplus_rule in ("passive", "bounded") and not self.experimental_price_gross_outflow:
            raise ValueError("Passive sales history requires gross outflow")
        if self.experimental_surplus_rule in ("passive", "bounded") and self.experimental_retail_replacement_floor:
            raise ValueError("Run passive and replacement floor diagnostics separately")
        if self.experimental_surplus_rule in PROPOSAL_RULES and self.experimental_consumption_rule != "baseline":
            raise ValueError("A small-basket proposal requires baseline-first consumption")
        if (self.experimental_surplus_rule in BUFFER_RULES and
                self.lifestyle_promotion_threshold > self.max_needs_increase):
            raise ValueError("The large increase must cover the promotion threshold")
        if (self.experimental_surplus_rule in ("uses", "working", "gradual-working", *PROPOSAL_RULES)
                and not 0 <= self.activity_discount < 1):
            raise ValueError("Turnover estimate requires a discount in [0,1)")
        if self.experimental_liquidity_single_inflow and (
                not self.experimental_personal_prices or self.experimental_local_liquidity_stock_bias <= 0
                or self.experimental_exchange_media_reserve_bias != 0):
            raise ValueError("Single inflow requires personal prices and only the local liquidity buffer")
        if self.experimental_retail_price_window not in (1, 4):
            raise ValueError("Retail price window must be 1 or 4")
        if self.experimental_price_gross_outflow and not self.experimental_personal_prices:
            raise ValueError("Own gross outflow requires personal prices")
        if self.experimental_complete_price_observations and not self.experimental_personal_prices:
            raise ValueError("Complete price observations require personal prices")
        if self.experimental_producer_deliveries and not self.experimental_price_gross_outflow:
            raise ValueError("Producer delivery test requires gross outflow for retailers")
        if self.experimental_retail_price_window != 1 and not self.experimental_personal_prices:
            raise ValueError("Retail price averaging requires personal prices")
        if self.experimental_retail_replacement_floor and not self.experimental_personal_prices:
            raise ValueError("Retail replacement floor requires personal prices")
        if self.experimental_retail_floor_in_scarcity and not self.experimental_retail_replacement_floor:
            raise ValueError("Scarcity test requires the retail replacement floor")
        if self.experimental_retail_step and (not self.experimental_personal_prices
                                              or self.experimental_retail_price_window != 1):
            raise ValueError("Retail step requires a single personal observation period")
        if self.experimental_personal_prices and not self.experimental_inventory_bid_limit:
            raise ValueError("Personal prices require the inventory bid limit")
        if self.experimental_inventory_bid_limit and (
                not self.experimental_stock_f64 or self.experimental_no_roundtrip or self.experimental_trade_memory):
            raise ValueError("Inventory bid limit requires float64 stock without either round-trip guard")
        if self.experimental_trade_memory and (not self.experimental_stock_f64 or self.experimental_no_roundtrip):
            raise ValueError("Trade memory requires float64 stock and replaces the no-roundtrip guard")
        if self.requires_stock_basket:
            if not (self.use_exact_legacy_mechanics and self.experimental_native_stage_math
                    and self.experimental_agent_basket_planning and self.experimental_session_replan_after_trade
                    and self.experimental_session_candidate_depth == 1 and self.experimental_session_replan_passes == 1
                    and not any((self.experimental_session_disable_replan_cache, self.legacy_extra_demand_round,
                                 self.experimental_disable_native_cycle_bridge, self.experimental_hybrid_consumption_stage,
                                 self.experimental_hybrid_surplus_stage, self.experimental_parallel_phenomenon_exchange,
                                 self.experimental_session_clearing_phenomenon_exchange))):
                raise ValueError("Stock experiments require the single-pass native after-trade basket")
        if self.population <= 0:
            raise ValueError("population must be positive")
        if self.goods <= 0:
            raise ValueError("goods must be positive")
        if self.acquaintances <= 0:
            raise ValueError("acquaintances must be positive")
        if self.active_acquaintances <= 0 or self.active_acquaintances > self.acquaintances:
            raise ValueError("active_acquaintances must be between 1 and acquaintances")
        if self.demand_candidates <= 0 or self.demand_candidates > self.goods:
            raise ValueError("demand_candidates must be between 1 and goods")
        if self.supply_candidates <= 0 or self.supply_candidates > self.goods:
            raise ValueError("supply_candidates must be between 1 and goods")
        if self.base_good_id_offset < 0:
            raise ValueError("base_good_id_offset must be non-negative")
        if self.base_good_id_stride <= 0:
            raise ValueError("base_good_id_stride must be positive")
        if not 0.0 <= self.talent_probability <= 1.0:
            raise ValueError("talent_probability must be between 0 and 1")
        if self.gifted_efficiency_bonus < 0.0:
            raise ValueError("gifted_efficiency_bonus must be non-negative")
        if self.gifted_efficiency_floor < self.initial_efficiency:
            raise ValueError("gifted_efficiency_floor must be at least initial_efficiency")
        if self.initial_stock_fraction < 0.0:
            raise ValueError("initial_stock_fraction must be non-negative")
        if self.initial_price <= 0.0:
            raise ValueError("initial_price must be positive")
        if not 0.0 <= self.initial_transparency <= 1.0:
            raise ValueError("initial_transparency must be between 0 and 1")
        if not 0.0 <= self.activity_discount <= 1.0:
            raise ValueError("activity_discount must be between 0 and 1")
        if self.initial_efficiency <= 0.0:
            raise ValueError("initial_efficiency must be positive")
        if self.stock_limit_multiplier <= 0.0:
            raise ValueError("stock_limit_multiplier must be positive")
        if not 0.0 <= self.spoilage_rate <= 1.0:
            raise ValueError("spoilage_rate must be between 0 and 1")
        if self.experimental_storage_class_mode not in STORAGE_CLASS_MODES:
            raise ValueError(f"experimental_storage_class_mode must be one of {sorted(STORAGE_CLASS_MODES)}")
        for name in (
            "experimental_poor_storage_spoilage_multiplier",
            "experimental_medium_storage_spoilage_multiplier",
            "experimental_good_storage_spoilage_multiplier",
            "experimental_poor_storage_target_multiplier",
            "experimental_medium_storage_target_multiplier",
            "experimental_good_storage_target_multiplier",
        ):
            if getattr(self, name) < 0.0:
                raise ValueError(f"{name} must be non-negative")
        if self.max_leisure_extra_multiplier < 0.0:
            raise ValueError("max_leisure_extra_multiplier must be non-negative")
        if self.leisure_stock_trade_bias < 0.0:
            raise ValueError("leisure_stock_trade_bias must be non-negative")
        if self.history <= 0:
            raise ValueError("history must be positive")
        if self.price_demand_elasticity not in {0, 1, 2}:
            raise ValueError("price_demand_elasticity must be 0, 1, or 2")
        if self.stock_spoil_threshold <= 0.0:
            raise ValueError("stock_spoil_threshold must be positive")
        if self.price_reduction <= 0.0 or self.price_reduction > 1.0:
            raise ValueError("price_reduction must be in (0, 1]")
        if self.price_hike < 1.0:
            raise ValueError("price_hike must be at least 1")
        if self.price_leap < 1.0:
            raise ValueError("price_leap must be at least 1")
        if self.legacy_price_floor is not None and self.legacy_price_floor < 0.0:
            raise ValueError("legacy_price_floor must be non-negative when provided")
        if not 0.0 <= self.use_value_price_floor_fraction <= 1.0:
            raise ValueError("use_value_price_floor_fraction must be between 0 and 1")
        if self.max_rise_in_elastic_need < 1.0:
            raise ValueError("max_rise_in_elastic_need must be at least 1")
        if not 0.0 < self.max_drop_in_elastic_need <= 1.0:
            raise ValueError("max_drop_in_elastic_need must be in (0, 1]")
        if not 0.0 < self.max_stocklimit_decrease <= 1.0:
            raise ValueError("max_stocklimit_decrease must be in (0, 1]")
        if self.max_stocklimit_increase < 1.0:
            raise ValueError("max_stocklimit_increase must be at least 1")
        if not 0.0 < self.max_efficiency_downgrade <= 1.0:
            raise ValueError("max_efficiency_downgrade must be in (0, 1]")
        if self.max_efficiency_upgrade < 1.0:
            raise ValueError("max_efficiency_upgrade must be at least 1")
        if self.max_needs_increase < 1.0:
            raise ValueError("max_needs_increase must be at least 1")
        if not 0.0 < self.max_needs_reduction <= 1.0:
            raise ValueError("max_needs_reduction must be in (0, 1]")
        if self.small_needs_increase < 1.0:
            raise ValueError("small_needs_increase must be at least 1")
        if self.lifestyle_promotion_threshold < self.small_needs_increase:
            raise ValueError("lifestyle_promotion_threshold must be at least small_needs_increase")
        if not 0.0 < self.small_needs_reduction <= 1.0:
            raise ValueError("small_needs_reduction must be in (0, 1]")
        if self.switch_time < 0.0:
            raise ValueError("switch_time must be non-negative")
        if self.min_trade_quantity <= 0.0:
            raise ValueError("min_trade_quantity must be positive")
        if self.trade_rounding_buffer < 0.0:
            raise ValueError("trade_rounding_buffer must be non-negative")
        if self.experimental_local_liquidity_stock_bias < 0.0:
            raise ValueError("experimental_local_liquidity_stock_bias must be non-negative")
        if self.experimental_local_liquidity_min_sales < 0.0:
            raise ValueError("experimental_local_liquidity_min_sales must be non-negative")
        if self.experimental_aspirational_stock_target < 0.0:
            raise ValueError("experimental_aspirational_stock_target must be non-negative")
        if self.experimental_exchange_media_reserve_bias < 0.0:
            raise ValueError("experimental_exchange_media_reserve_bias must be non-negative")
        if self.experimental_exchange_media_reserve_min_acceptance < 0.0:
            raise ValueError("experimental_exchange_media_reserve_min_acceptance must be non-negative")
        if self.experimental_exchange_media_reserve_bootstrap_floor < 0.0:
            raise ValueError("experimental_exchange_media_reserve_bootstrap_floor must be non-negative")
        if self.experimental_standardization_mode not in STANDARDIZATION_MODES:
            raise ValueError(
                f"experimental_standardization_mode must be one of {sorted(STANDARDIZATION_MODES)}"
            )
        if not 0.0 <= self.experimental_standardization_strength <= 1.0:
            raise ValueError("experimental_standardization_strength must be between 0 and 1")
        if self.experimental_transparency_learning_mode not in TRANSPARENCY_LEARNING_MODES:
            raise ValueError(
                "experimental_transparency_learning_mode must be one of "
                f"{sorted(TRANSPARENCY_LEARNING_MODES)}"
            )
        if not 0.0 <= self.experimental_endogenous_standardization_strength <= 1.0:
            raise ValueError("experimental_endogenous_standardization_strength must be between 0 and 1")
        if self.experimental_endogenous_standardization_need_power < 0.0:
            raise ValueError("experimental_endogenous_standardization_need_power must be non-negative")
        if self.experimental_session_replan_passes <= 0:
            raise ValueError("experimental_session_replan_passes must be positive")
        if self.experimental_session_candidate_depth <= 0:
            raise ValueError("experimental_session_candidate_depth must be positive")
        if self.cuda_friend_block <= 0:
            raise ValueError("cuda_friend_block must be positive")
        if self.cuda_goods_block <= 0:
            raise ValueError("cuda_goods_block must be positive")
        if self.experimental_hybrid_batches < 0:
            raise ValueError("experimental_hybrid_batches must be non-negative")
        if self.experimental_hybrid_frontier_size < 0:
            raise ValueError("experimental_hybrid_frontier_size must be non-negative")
        if self.experimental_hybrid_seed_stride <= 0:
            raise ValueError("experimental_hybrid_seed_stride must be positive")

    @property
    def agent_good_shape(self) -> tuple[int, int]:
        return (self.population, self.goods)

    @property
    def friend_shape(self) -> tuple[int, int]:
        return (self.population, self.acquaintances)

    @property
    def active_friend_shape(self) -> tuple[int, int]:
        return (self.population, self.active_acquaintances)

    @property
    def transparency_shape(self) -> tuple[int, int, int]:
        return (self.population, self.acquaintances, self.goods)

    @property
    def demand_candidate_shape(self) -> tuple[int, int]:
        return (self.population, self.demand_candidates)

    @property
    def supply_candidate_shape(self) -> tuple[int, int]:
        return (self.population, self.supply_candidates)

    @property
    def cycle_time_budget(self) -> float:
        return float(self.base_need_vector().sum())

    @property
    def leisure_time(self) -> float:
        return self.cycle_time_budget / float(self.goods)

    @property
    def learning_window(self) -> float:
        if self.activity_discount >= 0.999:
            return 1.0
        return 1.0 / max(1.0 - self.activity_discount, 1e-6)

    def gifted_count(self) -> int:
        return int(round(self.population * self.talent_probability))

    def base_need_vector(self) -> np.ndarray:
        source_good_ids = self.base_good_id_offset + (np.arange(self.goods, dtype=np.float32) * self.base_good_id_stride)
        return (source_good_ids + 1.0) ** 2

    def storage_class_codes(self) -> np.ndarray:
        """Return per-run product storage class codes.

        Codes are 0=poor, 1=medium, 2=good. The `mod3` mode deliberately uses
        the internal good index in the current run, not the external report
        good id. A thinned run such as g0,g3,g6 therefore still receives all
        three storage classes. The `rare-good` mode assigns the lowest-demand
        quartile to the good-storage class and leaves other goods medium.
        """
        mode = self.experimental_storage_class_mode
        if mode == "mod3":
            return (np.arange(self.goods, dtype=np.int32) % 3).astype(np.int32, copy=False)
        if mode == "rare-good":
            codes = np.ones((self.goods,), dtype=np.int32)
            demand_order = np.argsort(self.base_need_vector(), kind="stable")
            rare_count = max(1, int(np.ceil(self.goods / 4.0)))
            codes[demand_order[:rare_count]] = 2
            return codes
        return np.ones((self.goods,), dtype=np.int32)

    def storage_spoilage_rates(self) -> np.ndarray:
        rates = np.full((self.goods,), float(self.spoilage_rate), dtype=np.float32)
        if self.experimental_storage_class_mode == "none":
            return rates
        multipliers = np.asarray(
            [
                self.experimental_poor_storage_spoilage_multiplier,
                self.experimental_medium_storage_spoilage_multiplier,
                self.experimental_good_storage_spoilage_multiplier,
            ],
            dtype=np.float32,
        )
        return np.clip(rates * multipliers[self.storage_class_codes()], 0.0, 1.0).astype(np.float32, copy=False)

    def storage_target_multipliers(self) -> np.ndarray:
        multipliers = np.ones((self.goods,), dtype=np.float32)
        if self.experimental_storage_class_mode == "none":
            return multipliers
        class_multipliers = np.asarray(
            [
                self.experimental_poor_storage_target_multiplier,
                self.experimental_medium_storage_target_multiplier,
                self.experimental_good_storage_target_multiplier,
            ],
            dtype=np.float32,
        )
        return class_multipliers[self.storage_class_codes()].astype(np.float32, copy=False)

    def exchange_standardization_scores(self) -> np.ndarray:
        """Return product-level verification friction relief for phenomenon-path experiments.

        The scores are model-level product properties, not agent observations:
        they represent externally standardized or easily verified units such as
        coined metal, measured grain sacks, or another quality-certified good.
        A score of 0 leaves dyadic transparency unchanged; 1 removes the
        remaining verification friction for that good.
        """
        mode = self.experimental_standardization_mode
        strength = float(self.experimental_standardization_strength)
        scores = np.zeros((self.goods,), dtype=np.float32)
        if mode == "none" or strength <= 0.0:
            return scores

        base_need = self.base_need_vector()
        demand_order = np.argsort(base_need, kind="stable")
        quartile = max(1, int(np.ceil(self.goods / 4.0)))

        if mode == "rare":
            scores[demand_order[:quartile]] = strength
        elif mode == "common":
            scores[demand_order[-quartile:]] = strength
        elif mode == "rare-gradient":
            if self.goods == 1:
                scores[demand_order[0]] = strength
            else:
                gradient = np.linspace(strength, 0.0, self.goods, dtype=np.float32)
                scores[demand_order] = gradient
        elif mode == "common-gradient":
            if self.goods == 1:
                scores[demand_order[0]] = strength
            else:
                gradient = np.linspace(0.0, strength, self.goods, dtype=np.float32)
                scores[demand_order] = gradient
        elif mode == "random":
            rng = np.random.default_rng(self.seed + self.experimental_standardization_random_seed)
            selected = rng.choice(self.goods, size=quartile, replace=False)
            scores[selected] = strength

        return np.clip(scores, 0.0, 1.0).astype(np.float32, copy=False)
