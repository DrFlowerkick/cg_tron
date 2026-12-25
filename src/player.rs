// tron player for MCTS

use super::Four;
use my_lib::my_mcts::GamePlayer;

#[derive(Debug, PartialEq, Eq, Hash, Clone, Copy, Default)]
pub struct TronPlayer(pub usize);

impl TronPlayer {
    pub fn new(index: usize) -> Self {
        Self(index)
    }
    pub fn next_player(&self, player_list: Four<bool>) -> Self {
        let mut index = self.0;
        loop {
            index = if index == player_list.len() - 1 {
                0
            } else {
                index + 1
            };
            if player_list[index] {
                return Self(index);
            }
        }
    }
    pub fn previous_player(&self, player_list: Four<bool>) -> Self {
        let mut index = self.0;
        loop {
            index = if index == 0 {
                player_list.len() - 1
            } else {
                index - 1
            };
            if player_list[index] {
                return Self(index);
            }
        }
    }
}

impl GamePlayer for TronPlayer {}
