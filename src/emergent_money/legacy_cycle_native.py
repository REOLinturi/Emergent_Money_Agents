from __future__ import annotations

from dataclasses import dataclass
import os

import numpy as np

from .legacy_search_backend import _load_native_search_module


@dataclass(slots=True)
class NativeLegacyCycleBackend:
    _native_module: object
    _runner: object
    _config: object
    _state: object
    _market: object

    @property
    def supports_run_exact_cycle(self) -> bool:
        return hasattr(self._native_module, 'run_exact_cycle')

    @property
    def supports_prepare_agent_for_consumption(self) -> bool:
        return hasattr(self._native_module, 'prepare_agent_for_consumption')

    @property
    def supports_produce_need(self) -> bool:
        return hasattr(self._native_module, 'produce_need')

    @property
    def supports_prepare_leisure_round(self) -> bool:
        return hasattr(self._native_module, 'prepare_leisure_round')

    @property
    def supports_run_exchange_stage(self) -> bool:
        return hasattr(self._native_module, 'run_exchange_stage')

    @property
    def supports_plan_exchange_basket(self) -> bool:
        return hasattr(self._native_module, 'plan_exchange_basket')

    @property
    def supports_run_agent_basket_exchange_stage(self) -> bool:
        return hasattr(self._native_module, 'run_agent_basket_exchange_stage')

    @property
    def supports_plan_parallel_phenomenon_candidates(self) -> bool:
        return hasattr(self._native_module, 'plan_parallel_phenomenon_candidates')

    @property
    def supports_execute_planned_parallel_phenomenon_batch(self) -> bool:
        return hasattr(self._native_module, 'execute_planned_parallel_phenomenon_batch')

    @property
    def supports_run_parallel_phenomenon_agent_tail(self) -> bool:
        return hasattr(self._native_module, 'run_parallel_phenomenon_agent_tail')

    @property
    def supports_run_parallel_phenomenon_stage(self) -> bool:
        return hasattr(self._native_module, 'run_parallel_phenomenon_stage')

    @property
    def supports_run_phenomenon_session_stage(self) -> bool:
        return hasattr(self._native_module, 'run_phenomenon_session_stage')

    @property
    def supports_surplus_production(self) -> bool:
        return hasattr(self._native_module, 'surplus_production')

    @property
    def supports_leisure_production(self) -> bool:
        return hasattr(self._native_module, 'leisure_production')

    @property
    def supports_end_agent_period(self) -> bool:
        return hasattr(self._native_module, 'end_agent_period')

    def run_exact_cycle(self, engine) -> None:
        _run_native_cycle(self._native_module, engine)

    def prepare_agent_for_consumption(self, *, agent_id: int) -> tuple[float, float]:
        state = self._state
        market = self._market
        config = self._config
        cycle_need_total, stock_consumed_total = self._native_module.prepare_agent_for_consumption(
            agent_id=agent_id,
            goods=config.goods,
            period_length=config.cycle_time_budget,
            history=config.history,
            basic_round_elastic=config.basic_round_elastic,
            stock_limit_multiplier=config.stock_limit_multiplier,
            max_needs_increase=config.max_needs_increase,
            max_needs_reduction=config.max_needs_reduction,
            small_needs_increase=config.small_needs_increase,
            lifestyle_promotion_threshold=config.lifestyle_promotion_threshold,
            small_needs_reduction=config.small_needs_reduction,
            base_need=state.base_need,
            need=state.need,
            stock=state.stock,
            purchase_price=state.purchase_price,
            sales_price=state.sales_price,
            purchased_last_period=state.purchased_last_period,
            recent_sales=state.recent_sales,
            sold_this_period=state.sold_this_period,
            sold_last_period=state.sold_last_period,
            recent_purchases=state.recent_purchases,
            efficiency=state.efficiency,
            period_failure=state.period_failure,
            period_time_debt=state.period_time_debt,
            needs_level=state.needs_level,
            recent_needs_increment=state.recent_needs_increment,
            market_elastic_need=market.elastic_need,
        )
        return float(cycle_need_total), float(stock_consumed_total)

    def produce_need(self, *, agent_id: int) -> float:
        state = self._state
        produced_total = self._native_module.produce_need(
            agent_id=agent_id,
            goods=self._config.goods,
            efficiency=state.efficiency,
            need=state.need,
            time_remaining=state.time_remaining,
            recent_production=state.recent_production,
            produced_this_period=state.produced_this_period,
            timeout=state.timeout,
        )
        return float(produced_total)

    def prepare_leisure_round(self, *, agent_id: int) -> tuple[bool, float, float]:
        state = self._state
        market = self._market
        config = self._config
        has_extra, extra_need_total, stock_consumed_total = self._native_module.prepare_leisure_round(
            agent_id=agent_id,
            goods=config.goods,
            period_length=config.cycle_time_budget,
            history=config.history,
            leisure_time=config.leisure_time,
            max_needs_increase=config.max_needs_increase,
            max_leisure_extra_multiplier=config.max_leisure_extra_multiplier,
            small_needs_increase=config.small_needs_increase,
            basic_round_elastic=config.basic_round_elastic,
            market_elastic_need=market.elastic_need,
            time_remaining=state.time_remaining,
            needs_level=state.needs_level,
            recent_needs_increment=state.recent_needs_increment,
            need=state.need,
            stock=state.stock,
        )
        return bool(has_extra), float(extra_need_total), float(stock_consumed_total)

    def run_exchange_stage(self, *, agent_id: int, deal_type: int) -> tuple[int, int, float, float]:
        proposed_count, accepted_count, accepted_volume, inventory_trade_volume = self._native_module.run_exchange_stage(
            self._runner,
            agent_id=agent_id,
            deal_type=deal_type,
        )
        return int(proposed_count), int(accepted_count), float(accepted_volume), float(inventory_trade_volume)

    def run_agent_basket_exchange_stage(self, *, agent_id: int, deal_type: int) -> tuple[int, int, float, float]:
        proposed_count, accepted_count, accepted_volume, inventory_trade_volume = self._native_module.run_agent_basket_exchange_stage(
            self._runner,
            agent_id=agent_id,
            deal_type=deal_type,
        )
        return int(proposed_count), int(accepted_count), float(accepted_volume), float(inventory_trade_volume)

    def plan_exchange_basket(
        self,
        *,
        agent_id: int,
        deal_type: int,
        forbidden_offer_by_need,
    ) -> list[tuple[float, int, int, int, int]]:
        state = self._state
        market = self._market
        config = self._config
        standardization_scores = config.exchange_standardization_scores()
        kwargs = dict(
            agent_id=agent_id,
            deal_type=deal_type,
            goods=config.goods,
            acquaintances=config.acquaintances,
            initial_transparency=config.initial_transparency,
            history=config.history,
            local_liquidity_stock_bias=config.experimental_local_liquidity_stock_bias,
            local_liquidity_min_sales=config.experimental_local_liquidity_min_sales,
            aspirational_stock_target=config.experimental_aspirational_stock_target,
            exchange_media_reserve_bias=config.experimental_exchange_media_reserve_bias,
            exchange_media_reserve_min_acceptance=config.experimental_exchange_media_reserve_min_acceptance,
            exchange_media_reserve_bootstrap_floor=config.experimental_exchange_media_reserve_bootstrap_floor,
            disable_offer_prefilter=config.experimental_session_disable_offer_prefilter,
            market_elastic_need=market.elastic_need,
            base_need=state.base_need,
            forbidden_offer_by_need=forbidden_offer_by_need,
            stock=state.stock,
            role=state.role,
            stock_limit=state.stock_limit,
            purchase_price=state.purchase_price,
            sales_price=state.sales_price,
            needs_level=state.needs_level,
            transparency=state.transparency,
            friend_id=state.friend_id,
            need=state.need,
            recent_sales=state.recent_sales,
            recent_purchases=state.recent_purchases,
            recent_inventory_inflow=state.recent_inventory_inflow,
            recent_production=state.recent_production,
            friend_sold=state.friend_sold,
        )
        kwargs["standardization_scores"] = standardization_scores
        try:
            result = self._native_module.plan_exchange_basket(**kwargs)
        except TypeError as exc:
            if bool(np.any(standardization_scores > 0.0)):
                raise RuntimeError(
                    "experimental standardization requires rebuilding and reinstalling the Rust native extension"
                ) from exc
            kwargs.pop("standardization_scores", None)
            result = self._native_module.plan_exchange_basket(**kwargs)
        return [
            (float(score), int(need_good), int(friend_slot), int(friend_id), int(offer_good))
            for score, need_good, friend_slot, friend_id, offer_good in result
        ]

    def plan_parallel_phenomenon_candidates(
        self,
        *,
        deal_type: int,
        proposer_ids: tuple[int, ...],
        blocked_partner_ids: set[int],
        one_candidate_per_agent: bool,
    ) -> list[tuple[float, int, int, float, int, int, int, int, float, float, float, float]]:
        state = self._state
        market = self._market
        config = self._config
        result = self._native_module.plan_parallel_phenomenon_candidates(
            deal_type=deal_type,
            goods=config.goods,
            acquaintances=config.acquaintances,
            initial_transparency=config.initial_transparency,
            history=config.history,
            local_liquidity_stock_bias=config.experimental_local_liquidity_stock_bias,
            local_liquidity_min_sales=config.experimental_local_liquidity_min_sales,
            aspirational_stock_target=config.experimental_aspirational_stock_target,
            exchange_media_reserve_bias=config.experimental_exchange_media_reserve_bias,
            exchange_media_reserve_min_acceptance=config.experimental_exchange_media_reserve_min_acceptance,
            exchange_media_reserve_bootstrap_floor=config.experimental_exchange_media_reserve_bootstrap_floor,
            min_trade_quantity=config.min_trade_quantity,
            trade_rounding_buffer=config.trade_rounding_buffer,
            proposer_ids=np.asarray(proposer_ids, dtype=np.int32),
            blocked_partner_ids=np.asarray(tuple(blocked_partner_ids), dtype=np.int32),
            market_elastic_need=market.elastic_need,
            base_need=state.base_need,
            stock=state.stock,
            role=state.role,
            stock_limit=state.stock_limit,
            purchase_price=state.purchase_price,
            sales_price=state.sales_price,
            needs_level=state.needs_level,
            transparency=state.transparency,
            friend_id=state.friend_id,
            need=state.need,
            recent_sales=state.recent_sales,
            recent_purchases=state.recent_purchases,
            recent_inventory_inflow=state.recent_inventory_inflow,
            recent_production=state.recent_production,
            friend_sold=state.friend_sold,
            one_candidate_per_agent=one_candidate_per_agent,
        )
        return [
            (
                float(score),
                int(agent_id),
                int(need_good),
                float(max_need),
                int(friend_slot),
                int(friend_id),
                int(offer_good),
                int(reciprocal_slot),
                float(max_exchange),
                float(switch_average),
                float(need_transparency),
                float(receiving_transparency),
            )
            for (
                score,
                agent_id,
                need_good,
                max_need,
                friend_slot,
                friend_id,
                offer_good,
                reciprocal_slot,
                max_exchange,
                switch_average,
                need_transparency,
                receiving_transparency,
            ) in result
        ]

    def execute_planned_parallel_phenomenon_batch(self, candidates) -> tuple[int, float, float, float]:
        if not candidates:
            return 0, 0.0, 0.0, 0.0
        deal_type = int(candidates[0].deal_type)
        for candidate in candidates:
            if int(candidate.deal_type) != deal_type or candidate.execution_plan is None:
                raise ValueError("native planned batch execution requires one deal_type and execution plans")
        result = self._native_module.execute_planned_parallel_phenomenon_batch(
            runner=self._runner,
            deal_type=deal_type,
            agent_ids=np.asarray([candidate.agent_id for candidate in candidates], dtype=np.int32),
            need_goods=np.asarray([candidate.need_good for candidate in candidates], dtype=np.int32),
            max_needs=np.asarray([candidate.max_need for candidate in candidates], dtype=np.float64),
            scores=np.asarray([candidate.exchange.score for candidate in candidates], dtype=np.float32),
            friend_slots=np.asarray([candidate.exchange.friend_slot for candidate in candidates], dtype=np.int32),
            friend_ids_input=np.asarray([candidate.exchange.friend_id for candidate in candidates], dtype=np.int32),
            offer_goods=np.asarray([candidate.exchange.offer_good for candidate in candidates], dtype=np.int32),
            reciprocal_slots_input=np.asarray(
                [candidate.execution_plan.reciprocal_slot for candidate in candidates],
                dtype=np.int32,
            ),
            max_exchanges=np.asarray(
                [candidate.execution_plan.max_exchange for candidate in candidates],
                dtype=np.float64,
            ),
            switch_averages=np.asarray(
                [candidate.execution_plan.switch_average for candidate in candidates],
                dtype=np.float64,
            ),
            need_transparencies=np.asarray(
                [candidate.execution_plan.need_transparency for candidate in candidates],
                dtype=np.float64,
            ),
            receiving_transparencies=np.asarray(
                [candidate.execution_plan.receiving_transparency for candidate in candidates],
                dtype=np.float64,
            ),
        )
        executed_count, scheduled_quantity_total, executed_quantity_total, inventory_trade_volume = result
        return (
            int(executed_count),
            float(scheduled_quantity_total),
            float(executed_quantity_total),
            float(inventory_trade_volume),
        )

    def run_parallel_phenomenon_agent_tail(
        self,
        *,
        agent_id: int,
        deal_type: int,
        attempts_remaining: int,
    ) -> tuple[int, float, float, float, int]:
        result = self._native_module.run_parallel_phenomenon_agent_tail(
            runner=self._runner,
            agent_id=int(agent_id),
            deal_type=int(deal_type),
            attempts_remaining=int(attempts_remaining),
        )
        executed_count, scheduled_quantity_total, executed_quantity_total, inventory_trade_volume, attempts_used = result
        return (
            int(executed_count),
            float(scheduled_quantity_total),
            float(executed_quantity_total),
            float(inventory_trade_volume),
            int(attempts_used),
        )

    def run_parallel_phenomenon_stage(
        self,
        *,
        deal_type: int,
        proposer_ids: tuple[int, ...],
        max_attempts: int,
    ) -> tuple[int, int, int, int, float, float, float, int, int]:
        result = self._native_module.run_parallel_phenomenon_stage(
            runner=self._runner,
            deal_type=int(deal_type),
            proposer_ids=np.asarray(proposer_ids, dtype=np.int32),
            max_attempts=int(max_attempts),
        )
        (
            wave_count,
            candidate_agents_total,
            scheduled_exchanges_total,
            dropped_exchanges_total,
            scheduled_quantity_total,
            executed_quantity_total,
            inventory_trade_volume,
            exhausted_agents_total,
            stalled_waves_total,
        ) = result
        return (
            int(wave_count),
            int(candidate_agents_total),
            int(scheduled_exchanges_total),
            int(dropped_exchanges_total),
            float(scheduled_quantity_total),
            float(executed_quantity_total),
            float(inventory_trade_volume),
            int(exhausted_agents_total),
            int(stalled_waves_total),
        )

    def run_phenomenon_session_stage(
        self,
        *,
        deal_type: int,
        proposer_ids: tuple[int, ...],
        max_attempts: int,
    ) -> tuple[int, int, float, float, int]:
        _check_inventory_policy(self._native_module, self._config)
        result = self._native_module.run_phenomenon_session_stage(
            runner=self._runner,
            deal_type=int(deal_type),
            proposer_ids=np.asarray(proposer_ids, dtype=np.int32),
            max_attempts=int(max_attempts),
        )
        proposed_count, accepted_count, accepted_volume, inventory_trade_volume, active_session_agents = result
        return (
            int(proposed_count),
            int(accepted_count),
            float(accepted_volume),
            float(inventory_trade_volume),
            int(active_session_agents),
        )

    def surplus_production(self, *, agent_id: int) -> float:
        state = self._state
        produced_total = self._native_module.surplus_production(
            agent_id=agent_id,
            goods=self._config.goods,
            switch_time=self._config.switch_time,
            stock_limit_multiplier=self._config.stock_limit_multiplier,
            price_hike=self._config.price_hike,
            base_need=state.base_need,
            stock=state.stock,
            stock_limit=state.stock_limit,
            talent_mask=state.talent_mask,
            purchase_times=state.purchase_times,
            efficiency=state.efficiency,
            sales_price=state.sales_price,
            time_remaining=state.time_remaining,
            recent_production=state.recent_production,
            produced_this_period=state.produced_this_period,
        )
        return float(produced_total)

    def leisure_production(self, *, agent_id: int) -> float:
        state = self._state
        produced_total = self._native_module.leisure_production(
            agent_id=agent_id,
            goods=self._config.goods,
            stock=state.stock,
            stock_limit=state.stock_limit,
            talent_mask=state.talent_mask,
            purchase_price=state.purchase_price,
            time_remaining=state.time_remaining,
            recent_production=state.recent_production,
            produced_this_period=state.produced_this_period,
        )
        return float(produced_total)

    def end_agent_period(self, *, cycle: int, agent_id: int) -> None:
        state = self._state
        market = self._market
        config = self._config
        if config.experimental_personal_prices:
            raise RuntimeError("Personal prices require the native cycle or native agent event driver")
        self._native_module.end_agent_period(
            agent_id=agent_id,
            cycle=cycle,
            goods=config.goods,
            acquaintances=config.acquaintances,
            history=config.history,
            initial_efficiency=config.initial_efficiency,
            gifted_efficiency_floor=config.gifted_efficiency_floor,
            initial_transparency=config.initial_transparency,
            stock_limit_multiplier=config.stock_limit_multiplier,
            activity_discount=config.activity_discount,
            spoilage_rate=config.spoilage_rate,
            storage_spoilage_rates=config.storage_spoilage_rates(),
            storage_target_multipliers=config.storage_target_multipliers(),
            stock_spoil_threshold=config.stock_spoil_threshold,
            price_reduction=config.price_reduction,
            price_hike=config.price_hike,
            price_leap=config.price_leap,
            min_trade_quantity=config.min_trade_quantity,
            legacy_price_floor=config.legacy_price_floor,
            max_stocklimit_decrease=config.max_stocklimit_decrease,
            max_stocklimit_increase=config.max_stocklimit_increase,
            max_efficiency_downgrade=config.max_efficiency_downgrade,
            max_efficiency_upgrade=config.max_efficiency_upgrade,
            base_need=state.base_need,
            stock=state.stock,
            stock_limit=state.stock_limit,
            previous_stock_limit=state.previous_stock_limit,
            efficiency=state.efficiency,
            learned_efficiency=state.learned_efficiency,
            recent_production=state.recent_production,
            recent_sales=state.recent_sales,
            recent_purchases=state.recent_purchases,
            recent_inventory_inflow=state.recent_inventory_inflow,
            recent_purchase_value=state.recent_purchase_value,
            recent_sales_value=state.recent_sales_value,
            recent_inventory_inflow_value=state.recent_inventory_inflow_value,
            produced_this_period=state.produced_this_period,
            produced_last_period=state.produced_last_period,
            sold_this_period=state.sold_this_period,
            sold_last_period=state.sold_last_period,
            purchased_this_period=state.purchased_this_period,
            purchased_last_period=state.purchased_last_period,
            purchase_times=state.purchase_times,
            sales_times=state.sales_times,
            sum_period_purchase_value=state.sum_period_purchase_value,
            sum_period_sales_value=state.sum_period_sales_value,
            spoilage=state.spoilage,
            periodic_spoilage=state.periodic_spoilage,
            talent_mask=state.talent_mask,
            role=state.role,
            purchase_price=state.purchase_price,
            sales_price=state.sales_price,
            friend_activity=state.friend_activity,
            friend_purchased=state.friend_purchased,
            friend_sold=state.friend_sold,
            friend_id=state.friend_id,
            reputation_product_experience=state.reputation_product_experience,
            reputation_seller_activity=state.reputation_seller_activity,
            reputation_seller_breadth=state.reputation_seller_breadth,
            transparency=state.transparency,
            needs_level=state.needs_level,
            market_elastic_need=market.elastic_need,
            market_periodic_spoilage=market.periodic_spoilage,
            use_value_price_floor_fraction=config.use_value_price_floor_fraction,
            transparency_recent_count=config.experimental_transparency_learning_mode == "recent-count",
            endogenous_standardization_strength=config.experimental_endogenous_standardization_strength,
            endogenous_standardization_need_power=config.experimental_endogenous_standardization_need_power,
        )


def build_native_legacy_cycle_backend(runner) -> NativeLegacyCycleBackend | None:
    native_module = _load_native_search_module()
    if native_module is None:
        return None
    return NativeLegacyCycleBackend(
        _native_module=native_module,
        _runner=runner,
        _config=runner.config,
        _state=runner.state,
        _market=runner.market,
    )


def native_exact_cycle_available() -> bool:
    native_module = _load_native_search_module()
    return native_module is not None and hasattr(native_module, 'run_exact_cycle')


def can_use_native_legacy_cycle(engine) -> bool:
    config = engine.config
    if config.experimental_disable_native_cycle_bridge:
        return False
    if hasattr(engine, '_exchange_stage_trace_log'):
        return False
    if (
        config.experimental_hybrid_consumption_stage
        or config.experimental_hybrid_surplus_stage
        or config.experimental_parallel_phenomenon_exchange
        or config.experimental_session_clearing_phenomenon_exchange
    ):
        return False
    return bool(
        config.use_exact_legacy_mechanics
        and (
            config.experimental_native_stage_math
            or config.experimental_native_exchange_stage
            or config.experimental_agent_basket_planning
        )
    )


def run_native_legacy_cycle(engine) -> bool:
    native_module = _load_native_search_module()
    if native_module is None or not hasattr(native_module, 'run_exact_cycle'):
        return False
    _run_native_cycle(native_module, engine)
    return True


def _check_inventory_policy(native_module, config) -> None:
    from .config import BUDGET_RULES, BUFFER_RULES, PROPOSAL_RULES
    if config.experimental_surplus_rule in BUFFER_RULES and getattr(native_module, 'BUFFER_ABI', 0) != 1:
        raise RuntimeError("Private basket buffer requires the matching native build")
    if config.experimental_surplus_rule in PROPOSAL_RULES and getattr(native_module, 'PROPOSAL_ABI', 0) != 1:
        raise RuntimeError("Private basket proposal requires the matching native build")
    if config.experimental_retail_hold_bid and getattr(native_module, 'HOLD_BID_ABI', 0) != 1:
        raise RuntimeError("Bid hold requires the matching native build")
    if (config.experimental_consumption_rule != "proportional" or config.experimental_surplus_rule in BUDGET_RULES
        ) and getattr(native_module, 'CONSUMPTION_RULE_ABI', 0) != 1:
        raise RuntimeError("Consumption trial requires the matching native build")
    if config.experimental_surplus_rule != "legacy" and getattr(native_module, 'SURPLUS_RULE_ABI', 0) != 1:
        raise RuntimeError("Surplus valuation requires the matching native build")
    if config.experimental_complete_price_observations and getattr(native_module, 'COMPLETE_PRICE_ABI', 0) != 1:
        raise RuntimeError("Complete price observations require the matching native build")
    if config.experimental_producer_deliveries and getattr(native_module, 'PRODUCER_DELIVERY_ABI', 0) != 1:
        raise RuntimeError("Producer delivery test requires the matching native build")
    if config.experimental_liquidity_single_inflow and getattr(native_module, 'SINGLE_INFLOW_ABI', 0) != 1:
        raise RuntimeError("Single inflow requires the matching native build")
    if config.experimental_retail_floor_in_scarcity and getattr(native_module, 'RETAIL_SCARCITY_ABI', 0) != 1:
        raise RuntimeError("Retail floor in scarcity requires the matching native build")
    if config.experimental_price_gross_outflow and getattr(native_module, 'PRICE_OUTFLOW_ABI', 0) != 1:
        raise RuntimeError("Gross price outflow requires the matching native build")
    if config.experimental_retail_step and getattr(native_module, 'RETAIL_STEP_ABI', 0) != 1:
        raise RuntimeError("Retail step requires the matching native build")
    if config.experimental_retail_replacement_floor and getattr(native_module, 'RETAIL_FLOOR_ABI', 0) != 1:
        raise RuntimeError("Retail replacement floor requires the matching native build")
    if config.experimental_retail_price_window != 1 and getattr(native_module, 'RETAIL_WINDOW_ABI', 0) != 1:
        raise RuntimeError('Retail price averaging requires the isolated price-window build')
    if config.experimental_personal_prices and getattr(native_module, 'PERSONAL_PRICES_ABI', 0) != 1:
        raise RuntimeError('Personal prices require the isolated personal-price basket build')
    if config.experimental_inventory_bid_limit and getattr(native_module, 'BASKET_INVENTORY_BID_ABI', 0) != 1:
        raise RuntimeError('Inventory bid limit requires the isolated inventory-bid basket build')
    if config.experimental_trade_memory and getattr(native_module, 'BASKET_TRADE_MEMORY_ABI', 0) != 1:
        raise RuntimeError('Trade memory requires the isolated trade-memory basket build')


def _run_native_cycle(native_module, engine) -> None:
    requested = os.environ.get('EM_NATIVE_BASKET_SEARCH', 'auto')
    if requested not in ('auto', 'reference', 'optimized'):
        raise ValueError('EM_NATIVE_BASKET_SEARCH must be auto, reference or optimized')
    config = engine.config
    _check_inventory_policy(native_module, config)
    if config.tce_f64:
        if getattr(native_module, 'BASKET_TCE_ABI', 0) != 1:
            raise RuntimeError('Float64 TCE reporting requires the isolated TCE basket build')
        market = engine.state.market
        if market.periodic_tce_cost.dtype != np.float64 or market.cost_of_tce_in_time.dtype != np.float64:
            raise ValueError('Float64 TCE reporting requires both TCE arrays in float64')
    if (config.experimental_stock_f64 or config.experimental_no_roundtrip) and not getattr(
            native_module, 'BASKET_STOCK_ABI', 0):
        raise RuntimeError('Stock experiments require the new isolated Rust basket build')
    qualified = (
        config.experimental_agent_basket_planning
        and config.experimental_native_stage_math
        and config.experimental_session_replan_after_trade
        and not config.experimental_session_disable_replan_cache
        and config.experimental_session_candidate_depth == 1
        and not config.legacy_extra_demand_round
        and not config.experimental_hybrid_consumption_stage
        and not config.experimental_hybrid_surplus_stage
        and not config.experimental_parallel_phenomenon_exchange
        and not config.experimental_session_clearing_phenomenon_exchange
    )
    if getattr(native_module, 'BASKET_SEARCH_ABI', 0) >= 1:
        native_module.run_exact_cycle(engine, basket_search=requested)
    else:
        if requested == 'optimized' or (requested == 'auto' and qualified):
            raise RuntimeError(
                'Optimized basket search requires rebuilding the Rust extension; '
                'EM_NATIVE_BASKET_SEARCH=reference explicitly restores the old cycle.'
            )
        native_module.run_exact_cycle(engine)
