// game specific code

mod config;
mod heuristic;
mod outcome;
mod player;
mod score;
mod utils;

pub use heuristic::*;
use my_lib::{
    my_array::MyArray, my_compass::Compass, my_geometry::my_point::Point, my_mcts::MCTSGame,
};
pub use outcome::*;
pub use player::*;
pub use score::*;
pub use utils::*;

pub type Four<T> = MyArray<T, 4>;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct TronState {
    free: BitMap,
    tracks: Four<BitMap>,
    heads: Four<Point>,
    player_list: Four<bool>,
    current_player: TronPlayer,
    previous_player: TronPlayer,
    outcome: TronOutcome,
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

        Self {
            free,
            tracks,
            heads,
            player_list,
            current_player,
            previous_player,
            outcome,
        }
    }
    pub fn update_state(&mut self, my_index: usize, heads: Four<Point>) {
        // set players
        self.current_player = TronPlayer::new(my_index);
        self.previous_player = self.current_player.previous_player(self.player_list);

        let mut player = self.current_player.next_player(self.player_list);
        loop {
            if BitMap::is_valid_point(heads[player.0]) {
                self.heads[player.0] = heads[player.0];
                self.free.unset_bit(heads[player.0]);
                self.tracks[player.0].set_bit(heads[player.0]);
            } else {
                self.outcome.set_rank(player.0);
                self.set_player_dead(player);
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
    fn flood_fill(&self, single_player: Option<TronPlayer>) -> Four<BitMap> {
        let (player_list, mut player) = if let Some(sp) = single_player {
            // single_player mut be living player in player_list
            assert!(self.player_list[sp.0]);
            let mut pl: Four<bool> = Four::init(false, self.player_list.len());
            pl[sp.0] = true;
            (pl, sp)
        } else {
            (self.player_list, self.current_player)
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
            for row in 0..ROWS {
                if row == 0 {
                    neighbors.map[row] = (front[player.0].map[row] << 1)
                        | (front[player.0].map[row] >> 1)
                        | front[player.0].map[row + 1];
                } else if row == ROWS - 1 {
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
            }
            front[player.0] = new;
            owned[player.0] |= new;
            assigned |= new;
            if single_player.is_none() {
                player = player.next_player(player_list);
            }
        }
        owned
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct TronMCTSGame {}

impl MCTSGame for TronMCTSGame {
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
