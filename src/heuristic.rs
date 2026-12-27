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

    fn evaluate_move(
        state: &<TronGame as MCTSGame>::State,
        mv: &<TronGame as MCTSGame>::Move,
        heuristic_config: &Self::Config,
    ) -> TronScore {
        let new_state = TronGame::apply_move(state, mv);
        TronHeuristic::evaluate_state(&new_state, heuristic_config)
    }
}
