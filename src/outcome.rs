// tron outcome for MCTS

use super::Four;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct TronOutcome {
    pub remaining_players: u32,
    pub ranking: Four<u32>,
}

impl TronOutcome {
    pub fn new(num_players: usize) -> Self {
        let mut new = Self {
            remaining_players: num_players as u32,
            ranking: Four::init(num_players as u32 - 1, num_players),
        };
        for i in 0..num_players {
            new.ranking[i] = 0;
        }
        new
    }
    pub fn set_rank(&mut self, index: usize) -> bool {
        // set rank of player before you set player dead!
        self.remaining_players -= 1;
        self.ranking[index] = self.remaining_players;
        // final ranking?
        self.remaining_players == 1
    }
}
