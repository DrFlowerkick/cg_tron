// game specific code

mod config;
mod heuristic;
mod outcome;
mod player;
mod score;
mod simulation;
mod utils;

use std::hash::Hash;

pub use heuristic::*;
use my_lib::{
    my_array::MyArray, my_compass::Compass, my_geometry::my_point::Point, my_mcts::MCTSGame,
};
pub use outcome::*;
pub use player::*;
pub use score::*;
pub use simulation::*;
pub use utils::*;

pub type Four<T> = MyArray<T, 4>;

// ToDo: add flood_score to state and check out, how to
#[derive(Debug, Clone, Copy, Default)]
pub struct TronState {
    free: BitMap,
    tracks: Four<BitMap>,
    heads: Four<Point>,
    player_list: Four<bool>,
    current_player: TronPlayer,
    previous_player: TronPlayer,
    outcome: TronOutcome,
    flood_region: Four<BitMap>,
    flood_moves: Four<u32>,
    flood_score: TronScore,
}

impl PartialEq for TronState {
    fn eq(&self, other: &Self) -> bool {
        self.free == other.free
            && self.tracks == other.tracks
            && self.heads == other.heads
            && self.player_list == other.player_list
            && self.current_player == other.current_player
            && self.previous_player == other.previous_player
            && self.outcome == other.outcome
    }
}

impl Eq for TronState {}

impl Hash for TronState {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.free.hash(state);
        self.tracks.hash(state);
        self.heads.hash(state);
        self.player_list.hash(state);
        self.current_player.hash(state);
        self.previous_player.hash(state);
        self.outcome.hash(state);
    }
}

impl TronState {
    pub fn new(
        num_players: usize,
        my_index: usize,
        tails: Four<Point>,
        heads: Four<Point>,
    ) -> Self {
        // init bitmaps
        let mut free = BitMap::new_free();
        let mut tracks = MyArray::init(BitMap::new(), num_players);

        for (index, (tail, head)) in tails.iter().zip(heads.iter()).enumerate() {
            free.unset_bit(*tail);
            free.unset_bit(*head);
            tracks[index].set_bit(*tail);
            tracks[index].set_bit(*head);
        }

        // init player list
        let player_list = Four::init(true, num_players);

        // init players
        let current_player = TronPlayer::new(my_index);
        let previous_player = current_player.previous_player(player_list);

        // init outcome
        let outcome = TronOutcome::new(num_players);

        let mut out = Self {
            free,
            tracks,
            heads,
            player_list,
            current_player,
            previous_player,
            outcome,
            flood_region: Four::init(BitMap::new(), num_players),
            flood_moves: Four::init(0, num_players),
            flood_score: TronScore::new(num_players),
        };
        // ToDo: Do I need to update flood state at this point? I do not think so!
        out.update_flood_state();
        out
    }
    pub fn update_state_from_input(&mut self, my_index: usize, heads: Four<Point>) {
        // set players
        self.current_player = TronPlayer::new(my_index);
        self.previous_player = self.current_player.previous_player(self.player_list);

        let mut player = self.current_player.next_player(self.player_list);
        loop {
            if heads[player.0].x == 0 {
                // invalid
                self.outcome.set_rank(player.0);
                self.set_player_dead(player);
            } else {
                // valid
                self.heads[player.0] = heads[player.0];
                self.free.unset_bit(heads[player.0]);
                self.tracks[player.0].set_bit(heads[player.0]);
            }

            if player == self.current_player {
                break;
            }
            player = player.next_player(self.player_list);
        }
    }
    fn set_player_dead(&mut self, player: TronPlayer) {
        self.free |= self.tracks[player.0];
        self.tracks[player.0] = BitMap::new();
        self.player_list[player.0] = false;
    }
    fn iter_neighbors(&self, pos: Point) -> impl Iterator<Item = (Compass, Point)> {
        Compass::cardinals().into_iter().filter_map(move |c| {
            let n = pos.add(c);
            self.free.is_free(n).then_some((c, n))
        })
    }
    fn flood_fill(
        &self,
        single_player: Option<TronPlayer>,
        conflict: Option<BitMap>,
    ) -> Option<Four<BitMap>> {
        let (player_list, mut player) = if let Some(sp) = single_player {
            // single_player mut be living player in player_list
            assert!(self.player_list[sp.0]);
            let mut pl: Four<bool> = Four::init(false, self.player_list.len());
            pl[sp.0] = true;
            (pl, sp)
        } else {
            (self.player_list, self.current_player)
        };
        let conflict = if let Some(c) = conflict {
            c
        } else {
            BitMap::new()
        };
        let mut front: Four<BitMap> = Four::init(BitMap::new(), player_list.len());
        let mut active: Four<u32> = Four::init(0, player_list.len());
        for (index, head) in self
            .heads
            .iter()
            .zip(player_list.iter())
            .enumerate()
            .filter_map(|(i, (h, p))| p.then_some((i, *h)))
        {
            front[index].set_bit(head);
            active[index] = 1 << head.y;
        }
        let mut owned: Four<BitMap> = Four::init(BitMap::new(), player_list.len());
        let mut assigned = BitMap::new();

        while front.iter().any(|f| !f.is_all_zero()) {
            if front[player.0].is_all_zero() {
                player = player.next_player(player_list);
                continue;
            }

            let a = active[player.0];
            let row_mask = (a | a << 1 | a >> 1) & ACTIVE_ROWS_MASK;

            // 1.) create new front
            let mut new = [0; EROWS];
            let mut rm = row_mask;
            while rm != 0 {
                let row = rm.trailing_zeros() as usize;
                rm &= rm - 1;
                let neighbors = (front[player.0].map[row] << 1)
                    | (front[player.0].map[row] >> 1)
                    | front[player.0].map[row + 1]
                    | front[player.0].map[row - 1];
                new[row] = neighbors & self.free.map[row] & !assigned.map[row];
                if new[row] & conflict.map[row] > 1 {
                    return None;
                }
            }

            // 2.) apply new
            let mut new_active = 0;
            let mut rm = row_mask;
            while rm != 0 {
                let row = rm.trailing_zeros() as usize;
                rm &= rm - 1;
                front[player.0].map[row] = new[row];
                owned[player.0].map[row] |= new[row];
                assigned.map[row] |= new[row];
                if new[row] != 0 {
                    new_active |= 1 << row;
                }
            }
            active[player.0] = new_active;
            if single_player.is_none() {
                player = player.next_player(player_list);
            }
        }
        Some(owned)
    }
    fn update_flood_state(&mut self) {
        self.flood_region = self.flood_fill(None, None).unwrap();
        self.flood_moves = self
            .flood_region
            .iter()
            .zip(self.heads.iter())
            .map(|(r, h)| r.approximate_moves(*h))
            .collect();

        // ToDo: move k to config!
        let k = 5.0;
        let living = self.player_list.iter().filter(|&&l| l).count() as f32;

        // Effective steps: order of moves from current player.
        // Later moving players win draws of moves -> small bonus
        let mut eff: Four<f32> = Four::init(0.0, self.flood_moves.len());
        let mut pos = 0;
        for s in 0..self.flood_moves.len() {
            let p = (self.current_player.0 + s) % self.flood_moves.len();
            if self.player_list[p] {
                eff[p] = self.flood_moves[p] as f32 + 0.5 * pos as f32 / living;
                pos += 1;
            }
        }

        let duel = |moves_i: f32, moves_j: f32, k: f32| -> f32 {
            // 0..1, 0.5 would be both identical, which does not happen because of small bonus
            let r = moves_i / (moves_i + moves_j);
            // Sigmoid
            1.0 / (1.0 + (-k * (r - 0.5)).exp())
        };

        for i in 0..self.flood_moves.len() {
            if !self.player_list[i] {
                continue;
            }
            let mut sum = 0.0;
            let mut count = 0;
            for j in 0..self.flood_moves.len() {
                if j != i && self.player_list[j] {
                    sum += duel(eff[i], eff[j], k);
                    count += 1;
                }
            }
            self.flood_score.score[i] = if count == 0 { 1.0 } else { sum / count as f32 };
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct TronGame {}

impl MCTSGame for TronGame {
    type State = TronState;
    type Move = Compass;
    type Player = TronPlayer;
    type Outcome = TronOutcome;

    fn available_moves<'a>(state: &'a Self::State) -> Box<dyn Iterator<Item = Self::Move> + 'a> {
        let pos = state.heads[state.current_player.0];
        if state.iter_neighbors(pos).next().is_none() {
            return Box::new([Compass::N].into_iter());
        }
        Box::new(state.iter_neighbors(pos).map(|(c, _)| c))
    }

    fn apply_move(state: &Self::State, mv: &Self::Move) -> Self::State {
        let mut next_state = *state;
        next_state.previous_player = next_state.current_player;
        let pos = state.heads[state.current_player.0].add(*mv);
        if state.free.is_free(pos) {
            // free map tile -> move to it!
            next_state.free.unset_bit(pos);
            next_state.tracks[state.current_player.0].set_bit(pos);
            next_state.heads[state.current_player.0] = pos;
        } else {
            // collision or out of space!
            next_state.outcome.set_rank(next_state.current_player.0);
            next_state.player_list[state.current_player.0] = false;
            next_state.set_player_dead(state.current_player);
        }
        next_state.current_player = next_state
            .current_player
            .next_player(next_state.player_list);
        next_state
    }

    fn evaluate(state: &Self::State) -> Option<Self::Outcome> {
        (state.outcome.remaining_players == 1).then_some(state.outcome)
    }

    fn current_player(state: &Self::State) -> Self::Player {
        state.current_player
    }

    fn previous_player(state: &Self::State) -> Self::Player {
        state.previous_player
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{Rng, prelude::SliceRandom, rng};

    impl TronState {
        fn old_flood_fill(
            &self,
            single_player: Option<TronPlayer>,
            conflict: Option<BitMap>,
        ) -> Option<Four<BitMap>> {
            let (player_list, mut player) = if let Some(sp) = single_player {
                // single_player mut be living player in player_list
                assert!(self.player_list[sp.0]);
                let mut pl: Four<bool> = Four::init(false, self.player_list.len());
                pl[sp.0] = true;
                (pl, sp)
            } else {
                (self.player_list, self.current_player)
            };
            let conflict = if let Some(c) = conflict {
                c
            } else {
                BitMap::new()
            };
            let mut front: Four<BitMap> = Four::init(BitMap::new(), player_list.len());
            for (index, head) in self
                .heads
                .iter()
                .zip(player_list.iter())
                .enumerate()
                .filter_map(|(i, (h, p))| p.then_some((i, *h)))
            {
                front[index].set_bit(head);
            }
            let mut owned: Four<BitMap> = Four::init(BitMap::new(), player_list.len());
            let mut assigned = BitMap::new();

            while front.iter().any(|f| !f.is_all_zero()) {
                if front[player.0].is_all_zero() {
                    player = player.next_player(player_list);
                    continue;
                }
                let mut neighbors = BitMap::new();
                let mut new = BitMap::new();
                for row in 1..=ROWS {
                    // because of buffer rows and columns we have to make 2 small changes to original code
                    // original started at index 0: if row == 0 { 
                    if row == 1 {
                        neighbors.map[row] = (front[player.0].map[row] << 1)
                            | (front[player.0].map[row] >> 1)
                            | front[player.0].map[row + 1];
                    // and ended at ROWS - 1: } else if row == ROWS - 1 {
                    } else if row == ROWS {
                        neighbors.map[row] = (front[player.0].map[row] << 1)
                            | (front[player.0].map[row] >> 1)
                            | front[player.0].map[row - 1];
                    } else {
                        neighbors.map[row] = (front[player.0].map[row] << 1)
                            | (front[player.0].map[row] >> 1)
                            | front[player.0].map[row + 1]
                            | front[player.0].map[row - 1];
                    }
                    new.map[row] = neighbors.map[row] & self.free.map[row] & !assigned.map[row];
                    if new.map[row] & conflict.map[row] > 1 {
                        return None;
                    }
                }
                front[player.0] = new;
                owned[player.0] |= new;
                assigned |= new;
                if single_player.is_none() {
                    player = player.next_player(player_list);
                }
            }
            Some(owned)
        }
    }

    #[test]
    fn compare_flood_fill() {
        for run in 0..100 {
            // setup random game state
            let mut rng = rng();
            let num_players = rng.random_range(2..=4);
            let my_index = rng.random_range(0..num_players);

            let mut positions: Vec<Point> = (1..=ROWS as i64)
                .flat_map(|y| (1..=30 as i64).map(move |x| (x, y).into()))
                .collect();
            positions.shuffle(&mut rng);

            let mut tails: Four<Point> = Four::init((0, 0).into(), num_players);
            let mut heads: Four<Point> = Four::init((0, 0).into(), num_players);

            for i in 0..num_players {
                tails[i] = positions[2 * i];
                let offset = if i < my_index {
                    if positions[2 * i].x > 1 {
                        (-1, 0)
                    } else {
                        (1, 0)
                    }
                } else {
                    (0, 0)
                };
                heads[i] = positions[2 * i].add(offset);
            }

            let state = TronState::new(num_players, my_index, tails, heads);
            assert_eq!(
                state.flood_fill(None, None),
                state.old_flood_fill(None, None),
                "run {run} failed"
            );
        }
    }
}
