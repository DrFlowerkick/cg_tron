// heuristic for tron

use super::{Four, TronMCTSGame, TronScore};
use my_lib::my_mcts::{BaseHeuristicConfig, Heuristic, MCTSGame};

#[derive(Clone)]
pub struct TronHeuristic {}

impl Heuristic<TronMCTSGame, TronScore> for TronHeuristic {
    type Config = BaseHeuristicConfig;

    fn evaluate_state(
        state: &<TronMCTSGame as MCTSGame>::State,
        _heuristic_config: &Self::Config,
    ) -> TronScore {
        let owned = state.flood_fill(None);
        let owned: Four<u32> = owned.iter().map(|bm| bm.count_ones()).collect();
        let total = owned.iter().sum::<u32>() as f32;

        TronScore {
            score: owned.iter().map(|o| *o as f32 / total).collect(),
        }
    }

    fn evaluate_move(
        state: &<TronMCTSGame as MCTSGame>::State,
        mv: &<TronMCTSGame as MCTSGame>::Move,
        heuristic_config: &Self::Config,
    ) -> TronScore {
        let new_state = TronMCTSGame::apply_move(state, mv);
        TronHeuristic::evaluate_state(&new_state, heuristic_config)
    }
}
