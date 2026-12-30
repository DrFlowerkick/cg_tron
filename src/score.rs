// tron score for MCTS

use super::{Four, TronOutcome, TronPlayer};
use my_lib::my_mcts::{MCTSGame, SimulationScore};

#[derive(Debug, Clone, Copy, Default)]
pub struct TronScore {
    pub score: Four<f32>,
}

impl TronScore {
    pub fn new(num_players: usize) -> Self {
        Self {
            score: Four::init(0.0, num_players),
        }
    }
}

impl From<TronOutcome> for TronScore {
    fn from(value: TronOutcome) -> Self {
        let mut score: Four<f32> = Four::init(0.0, value.ranking.len());
        let worst_rank = (value.ranking.len() - 1) as f32;
        for (i, rank) in value.ranking.iter().enumerate() {
            let s = (worst_rank - *rank as f32) / worst_rank;
            score[i] = s;
        }
        TronScore { score }
    }
}

impl<G> SimulationScore<G> for TronScore
where
    G: MCTSGame<Player = TronPlayer, Outcome = TronOutcome>,
{
    fn get_player_score(&self, player: G::Player) -> f32 {
        self.score[player.0]
    }
}
