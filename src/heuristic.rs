// heuristic for tron

use super::{TronGame, TronScore};
use my_lib::my_mcts::{BaseHeuristicConfig, Heuristic, MCTSGame};

#[derive(Clone)]
pub struct TronHeuristic {}

impl Heuristic<TronGame, TronScore> for TronHeuristic {
    type Config = BaseHeuristicConfig;

    fn evaluate_state(
        state: &<TronGame as MCTSGame>::State,
        _heuristic_config: &Self::Config,
    ) -> TronScore {
        state.flood_score
    }
    fn update_state(state: &mut <TronGame as MCTSGame>::State, _heuristic_config: &Self::Config) {
        // ToDo: use heuristic config
        state.update_flood_state();
    }
}
