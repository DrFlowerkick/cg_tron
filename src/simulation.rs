// tron simulation policies for MCTS

use super::{TronGame, TronHeuristic, TronScore, TronState};
use my_lib::my_mcts::{BaseConfig, BaseHeuristicConfig, SimulationPolicy};

#[derive(Clone)]
pub struct SimFloodScore {}

impl SimulationPolicy<TronGame, TronScore, TronHeuristic, BaseConfig>
    for SimFloodScore
{
    fn should_cutoff(
        _current_turn: usize,
        state: &TronState,
        _depth: usize,
        _mcts_config: &BaseConfig,
        _heuristic_config: &BaseHeuristicConfig,
    ) -> Option<TronScore> {
        Some(state.flood_score)
    }
}
